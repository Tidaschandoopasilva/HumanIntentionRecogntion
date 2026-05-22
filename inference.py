#!/usr/bin/env python3
"""
=============================================================
EDGE-OPTIMIZED INFERENCE FOR COBOT PERCEPTION
=============================================================
Research Focus: Real-time inference with bounded latency
Key Features:
  • Dynamic computation based on urgency/certainty
  • Memory-bounded execution
  • Latency profiling & research metrics logging
  • Fallback to safe actions on timeout
  • ONNX/TFLite runtime support (optional)
=============================================================
USAGE:
  python inference.py --model trained_edge_model.npz [options]

  Options:
    --profile          : Enable latency/memory profiling
    --quantize         : Force int8 inference (if model supports)
    --sparse [local|strided|full] : Override attention pattern
    --urgency [low|medium|high] : Hint for dynamic computation
    --timeout_ms [N]   : Max inference time before fallback
    --export_metrics   : Save research metrics to JSON
=============================================================
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import cv2
from typing import Optional, Dict, List
from collections import deque
from dataclasses import dataclass, field

# Add model module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import EdgeConfig, EdgeCobotTransformer, Quantizer

def _run_model_with_watchdog(self, perception_vec: np.ndarray, urgency: str) -> Dict:
    import traceback   # add at top of method temporarily
    start = time.time()
    timeout_sec = self.cfg.timeout_ms / 1000.0

    seq = perception_vec[np.newaxis, :, :]
    validate_model_input(seq)

    try:
        result = self.model.forward(seq, urgency_hint=urgency,
                                    use_quantized=self.cfg.force_quantized)
    except Exception:
        traceback.print_exc()   # <-- prints full stack trace with line numbers
        raise

    if (time.time() - start) > timeout_sec:
        raise TimeoutError(f"Inference exceeded {self.cfg.timeout_ms}ms")

    result["action_probs"]  = np.asarray(result["action_probs"],  dtype=np.float32).reshape(N_ACTIONS)
    result["urgency_probs"] = np.asarray(result["urgency_probs"], dtype=np.float32).reshape(N_URGENCY)
    result["intent_probs"]  = np.asarray(result["intent_probs"],  dtype=np.float32).reshape(N_INTENT)

    return result
# ============================================================
# CONSTANTS
# ============================================================
SEQ_LEN   = 8
N_FEATURE = 50
N_ACTIONS = 10
N_URGENCY = 3
N_INTENT  = 12

ACTION_NAMES = [
    "Pause & Observe", "Approach for Handover", "Yield Workspace",
    "Assist with Task", "Alert Human", "Mirror Human Motion",
    "Hold Position", "Request Clarification", "Resume Autonomous", "Emergency Stop"
]
URGENCY_NAMES = ["low", "medium", "high"]
INTENT_NAMES  = [
    "Request_Help", "Offer_Collaboration", "Signal_Danger", "Request_Space",
    "Confirm_Task", "Express_Confusion", "Show_Satisfaction", "Indicate_Completion",
    "Request_Clarification", "Emergency_Stop", "Neutral_Observation", "Ambiguous_State"
]


# ============================================================
# EDGE INFERENCE CONFIGURATION
# ============================================================
@dataclass
class InferenceConfig:
    # Model loading
    model_path: str = "trained_edge_model.npz"
    force_quantized: bool = False

    # Edge optimizations
    sparse_attention: Optional[str] = None  # Override model config
    urgency_hint: str = "medium"            # "low"/"medium"/"high" for dynamic compute
    timeout_ms: float = 50.0               # Max inference time before fallback

    # Safety fallbacks
    fallback_action: str = "Pause & Observe"
    fallback_urgency: str = "medium"
    min_confidence: float = 0.3            # Below this, use fallback

    # Research profiling
    profile: bool = False
    export_metrics: bool = False
    metrics_path: str = "edge_inference_metrics.json"

    # Perception settings
    camera_width: int = 640
    camera_height: int = 480
    perception_fps_target: float = 15.0


# ============================================================
# SHAPE VALIDATION UTILITIES  (Layer 2 — Engine boundary)
# ============================================================
def validate_perception_output(seq: np.ndarray) -> None:
    """
    Strict check at the perception→engine boundary.
    perception pipeline MUST always output (SEQ_LEN, N_FEATURE).
    Raising here surfaces bugs in the encoder, not masks them.
    """
    assert seq.ndim == 2, (
        f"[SHAPE] Perception output must be 2-D (T, D), got shape {seq.shape}. "
        "Check EdgePerceptionPipeline.process_frame()."
    )
    assert seq.shape == (SEQ_LEN, N_FEATURE), (
        f"[SHAPE] Expected ({SEQ_LEN}, {N_FEATURE}), got {seq.shape}. "
        "Check SEQ_LEN / N_FEATURE constants match the model."
    )


def validate_model_input(x: np.ndarray) -> None:
    """
    Strict check at the engine→model boundary.
    Model forward MUST receive (1, T, D).
    """
    assert x.ndim == 3, (
        f"[SHAPE] Model input must be 3-D (B, T, D), got shape {x.shape}."
    )
    assert x.shape[0] == 1, (
        f"[SHAPE] Batch size must be 1 for edge inference, got {x.shape[0]}."
    )
    assert x.shape[2] == N_FEATURE, (
        f"[SHAPE] Feature dim must be {N_FEATURE}, got {x.shape[2]}."
    )


# ============================================================
# LATENCY-BOUNDED INFERENCE ENGINE  (Research Core)
# ============================================================
class EdgeInferenceEngine:
    """
    Research: Inference engine with hard latency bounds.
    Implements fallback mechanisms for edge reliability.
    """

    def __init__(self, cfg: InferenceConfig):
        self.cfg = cfg
        self.model: Optional[EdgeCobotTransformer] = None
        self.metrics_buffer = deque(maxlen=100)

        self._load_model()

        # History buffers — always store flat 1-D probability vectors
        self.action_history: deque = deque(maxlen=5)   # each entry: (N_ACTIONS,)
        self.urgency_history: deque = deque(maxlen=3)  # each entry: (N_URGENCY,)

        self.last_fallback_reason: Optional[str] = None

    # ----------------------------------------------------------
    def _load_model(self):
        """Load and validate edge model."""
        if not os.path.exists(self.cfg.model_path):
            print(f"[ERROR] Model not found: {self.cfg.model_path}")
            print("  Run train.py first to generate trained model")
            sys.exit(1)

        data = np.load(self.cfg.model_path, allow_pickle=True)

        cfg = EdgeConfig(**{k: v for k, v in data["config"].item().items()
                            if k in EdgeConfig.__dataclass_fields__})

        if self.cfg.sparse_attention:
            cfg.sparse_attention = self.cfg.sparse_attention

        self.model = EdgeCobotTransformer(cfg)

        self.model.patch_proj  = data["patch_proj"]
        self.model.pos_enc     = data["pos_enc"]
        self.model.cls_token   = data["cls_token"]
        self.model.head_action = data["head_action"]
        self.model.head_urgency = data["head_urgency"]
        self.model.head_intent  = data["head_intent"]
        self.model.policy_proj  = data["policy_proj"]

        for i in range(cfg.n_layers):
            layer = self.model.layers[i]
            layer.Wq    = data[f"layer{i}_Wq"]
            layer.Wk    = data[f"layer{i}_Wk"]
            layer.Wv    = data[f"layer{i}_Wv"]
            layer.Wo    = data[f"layer{i}_Wo"]
            layer.W1    = data[f"layer{i}_W1"]
            layer.W2    = data[f"layer{i}_W2"]
            layer.b1    = data[f"layer{i}_b1"]
            layer.b2    = data[f"layer{i}_b2"]
            layer.g1    = data[f"layer{i}_g1"]
            layer.g2    = data[f"layer{i}_g2"]
            layer.b_ln1 = data[f"layer{i}_b_ln1"]
            layer.b_ln2 = data[f"layer{i}_b_ln2"]

        if self.cfg.force_quantized and cfg.quantize_weights:
            print("[INFERENCE] Using int8 quantized inference")

        print(f"[MODEL] Loaded: {cfg.d_model}d, {cfg.n_layers}L, "
              f"quant={cfg.quantize_weights}, sparse={cfg.sparse_attention}")

    # ----------------------------------------------------------
    def infer_with_timeout(self, perception_vec: np.ndarray,
                           urgency_hint: Optional[str] = None) -> Dict:
        """
        Run inference with hard timeout + fallback.
        Layer 2: validate perception shape strictly before handing to model.
        """
        start_time = time.time()
        urgency = urgency_hint or self.cfg.urgency_hint

        # ── Layer 2 strict boundary check ────────────────────
        try:
            validate_perception_output(perception_vec)
        except AssertionError as shape_err:
            print(f"[SHAPE ERROR] {shape_err}")
            return self._apply_fallback({}, "shape_error", None)
        # ─────────────────────────────────────────────────────

        try:
            result = self._run_model_with_watchdog(perception_vec, urgency)

            action_conf = float(result["action_probs"].max())
            if action_conf < self.cfg.min_confidence:
                return self._apply_fallback(result, "low_confidence", action_conf)

            result = self._smooth_predictions(result)

            latency_ms = (time.time() - start_time) * 1000
            result["latency_ms"] = round(latency_ms, 2)
            self._record_metrics(result, latency_ms, "success")

            return result

        except TimeoutError:
            return self._apply_fallback({}, "timeout", None)
        except Exception as e:
            print(f"[INFERENCE] Error: {e}")
            return self._apply_fallback({}, "error", None)

    # ----------------------------------------------------------
    def _run_model_with_watchdog(self, perception_vec: np.ndarray,
                                 urgency: str) -> Dict:
        """
        Prepare input and run model with timeout check.

        Layer 2→3 boundary:
          perception_vec : (SEQ_LEN, N_FEATURE)  — already validated
          seq            : (1, SEQ_LEN, N_FEATURE) — model expects 3-D
        """
        start = time.time()
        timeout_sec = self.cfg.timeout_ms / 1000.0

        # ── Correct expand: (T, D) → (1, T, D) ──────────────
        seq = perception_vec[np.newaxis, :, :]   # shape: (1, SEQ_LEN, N_FEATURE)

        # ── Layer 2→3 strict boundary check ──────────────────
        validate_model_input(seq)
        # ─────────────────────────────────────────────────────

        result = self.model.forward(seq, urgency_hint=urgency,
                                    use_quantized=self.cfg.force_quantized)

        if (time.time() - start) > timeout_sec:
            raise TimeoutError(f"Inference exceeded {self.cfg.timeout_ms}ms")

        # ── Normalise outputs to strict 1-D vectors ──────────
        # Model.forward() must not reshape these, but we enforce here
        # to guard against future model changes breaking history buffers.
        result["action_probs"]  = np.asarray(result["action_probs"],  dtype=np.float32).reshape(N_ACTIONS)
        result["urgency_probs"] = np.asarray(result["urgency_probs"], dtype=np.float32).reshape(N_URGENCY)
        result["intent_probs"]  = np.asarray(result["intent_probs"],  dtype=np.float32).reshape(N_INTENT)
        # ─────────────────────────────────────────────────────

        return result

    # ----------------------------------------------------------
    def _apply_fallback(self, partial_result: Dict, reason: str,
                        confidence: Optional[float]) -> Dict:
        """Apply safe fallback when inference fails or is uncertain."""
        self.last_fallback_reason = reason

        action_probs  = np.full(N_ACTIONS,  0.1 / N_ACTIONS,  dtype=np.float32)
        urgency_probs = np.full(N_URGENCY,  0.1 / N_URGENCY,  dtype=np.float32)
        intent_probs  = np.full(N_INTENT,   1.0 / N_INTENT,   dtype=np.float32)

        # Set dominant fallback action
        fallback_action_names = ["Pause & Observe", "Hold Position", "Yield Workspace"]
        if self.cfg.fallback_action in fallback_action_names:
            action_idx = ACTION_NAMES.index(self.cfg.fallback_action)
        else:
            action_idx = 0
        action_probs[action_idx] += 0.9

        urgency_idx = URGENCY_NAMES.index(self.cfg.fallback_urgency)
        urgency_probs[urgency_idx] += 0.9

        # Re-normalise
        action_probs  /= action_probs.sum()
        urgency_probs /= urgency_probs.sum()

        fallback = {
            "action_probs":    action_probs,
            "urgency_probs":   urgency_probs,
            "intent_probs":    intent_probs,
            "policy_sims":     np.zeros(N_ACTIONS, dtype=np.float32),
            "cls_embedding":   None,
            "fallback":        True,
            "fallback_reason": reason,
            "fallback_confidence": confidence,
            "action_name":     self.cfg.fallback_action,
            "urgency_name":    self.cfg.fallback_urgency,
            "intent_name":     "Ambiguous_State",
            "latency_ms":      self.cfg.timeout_ms,
            "fallback_applied": True,
        }

        print(f"[FALLBACK] Applied: {reason} | Action: {self.cfg.fallback_action}")
        return fallback

    # ----------------------------------------------------------
    def _smooth_predictions(self, result: Dict) -> Dict:
        """
        Temporal smoothing for prediction stability.
        All history entries are guaranteed 1-D; no reshape needed here.
        Higher urgency → less smoothing (more responsive).
        """
        urgency_idx = URGENCY_NAMES.index(result.get("urgency_name", "medium"))
        alpha = 0.3 + urgency_idx * 0.25  # 0.30 / 0.55 / 0.80

        action_probs  = result["action_probs"]   # (N_ACTIONS,)  — already 1-D
        urgency_probs = result["urgency_probs"]  # (N_URGENCY,)  — already 1-D

        if len(self.action_history) > 0:
            avg_action   = np.mean(np.stack(self.action_history, axis=0), axis=0)
            action_probs = alpha * action_probs + (1.0 - alpha) * avg_action

        if len(self.urgency_history) > 0:
            avg_urgency   = np.mean(np.stack(self.urgency_history, axis=0), axis=0)
            urgency_probs = alpha * urgency_probs + (1.0 - alpha) * avg_urgency

        # Store copies (already 1-D, no flatten needed)
        self.action_history.append(action_probs.copy())
        self.urgency_history.append(urgency_probs.copy())

        # Re-normalise
        result["action_probs"]  = action_probs  / (action_probs.sum()  + 1e-6)
        result["urgency_probs"] = urgency_probs / (urgency_probs.sum() + 1e-6)

        return result

    # ----------------------------------------------------------
    def _record_metrics(self, result: Dict, latency_ms: float, status: str):
        """Record inference metrics for research analysis."""
        if not self.cfg.profile:
            return

        metrics = {
            "timestamp":          time.time(),
            "latency_ms":         round(latency_ms, 2),
            "status":             status,
            "quantized":          result.get("quantized", False),
            "sparse_attention":   result.get("sparse_attention", "full"),
            "early_exit":         result.get("early_exit") is not None,
            "layers_executed":    result.get("layers_executed", self.model.cfg.n_layers),
            "memory_mb":          result.get("memory_mb", 0),
            "action_confidence":  float(result["action_probs"].max()),
            "urgency_confidence": float(result["urgency_probs"].max()),
            "fallback_applied":   result.get("fallback", False),
        }

        self.metrics_buffer.append(metrics)

        if self.cfg.export_metrics and len(self.metrics_buffer) % 50 == 0:
            self._export_metrics()

    # ----------------------------------------------------------
    def _export_metrics(self):
        """Export collected metrics to JSON for research analysis."""
        if not self.metrics_buffer:
            return

        metrics_list = list(self.metrics_buffer)
        latencies    = [m["latency_ms"] for m in metrics_list]

        summary = {
            "total_samples": len(metrics_list),
            "latency": {
                "mean_ms": round(np.mean(latencies), 2),
                "std_ms":  round(np.std(latencies),  2),
                "p95_ms":  round(np.percentile(latencies, 95), 2),
                "max_ms":  round(max(latencies), 2),
            },
            "early_exit_rate":            round(np.mean([m["early_exit"]         for m in metrics_list]), 3),
            "fallback_rate":              round(np.mean([m["fallback_applied"]    for m in metrics_list]), 3),
            "avg_memory_mb":              round(np.mean([m["memory_mb"]           for m in metrics_list]), 2),
            "quantized_inference_rate":   round(np.mean([m["quantized"]           for m in metrics_list]), 3),
        }

        export_data = {"summary": summary, "samples": metrics_list[-100:]}

        with open(self.cfg.metrics_path, "w") as f:
            json.dump(export_data, f, indent=2)

        print(f"[METRICS] Exported to {self.cfg.metrics_path}")
        print(f"  Latency: {summary['latency']['mean_ms']:.1f}±{summary['latency']['std_ms']:.1f}ms "
              f"(p95: {summary['latency']['p95_ms']:.1f}ms)")
        print(f"  Early exit: {summary['early_exit_rate']*100:.1f}% | "
              f"Fallback: {summary['fallback_rate']*100:.1f}%")


# ============================================================
# SIMPLIFIED PERCEPTION PIPELINE  (Research Prototype)
# ============================================================
class EdgePerceptionPipeline:
    """
    Simplified perception for research testing.
    Layer 1 contract: process_frame() ALWAYS returns (SEQ_LEN, N_FEATURE) float32.
    """

    def __init__(self, width: int = 640, height: int = 480):
        self.width     = width
        self.height    = height
        self.n_feature = N_FEATURE

        # Temporal buffer — each entry is a 1-D vector of shape (N_FEATURE,)
        self._pad    = np.zeros(N_FEATURE, dtype=np.float32)
        self.buffer: deque = deque(maxlen=SEQ_LEN)

        self.mock_intent_idx = 0
        self.mock_objects    = ["tool", "part"]

    # ----------------------------------------------------------
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process camera frame → perception sequence.
        Returns: np.ndarray of shape (SEQ_LEN, N_FEATURE), dtype float32.

        Layer 1 guarantee: output shape is ALWAYS (SEQ_LEN, N_FEATURE).
        The assert at the end is a development-time tripwire — remove only
        after the full perception pipeline is validated end-to-end.
        """
        # --- Mock perception (replace with real modules in production) ---
        intent_probs = np.zeros(N_INTENT, dtype=np.float32)
        intent_probs[self.mock_intent_idx]              = 0.7
        intent_probs[(self.mock_intent_idx + 1) % N_INTENT] = 0.2
        intent_probs += 0.1 / N_INTENT
        intent_probs /= intent_probs.sum()
        self.mock_intent_idx = (self.mock_intent_idx + 1) % N_INTENT

        certainty      = "certain" if np.random.random() > 0.3 else "uncertain"
        objects        = self.mock_objects if np.random.random() > 0.5 else []
        joints_visible = np.random.randint(10, 33)
        conf           = np.random.uniform(0.5, 0.99)
        human_distance = np.random.uniform(0.5, 2.5)
        task_phase     = np.random.choice(["setup", "execute", "handover", "cleanup"])

        vec = self._encode_perception(
            intent_probs, certainty, objects, [], joints_visible,
            conf, "low", human_distance, task_phase
        )
        # vec must be 1-D (N_FEATURE,) — assert guards encoder output
        assert vec.ndim == 1 and vec.shape[0] == N_FEATURE, \
            f"[PERCEPTION] _encode_perception must return ({N_FEATURE},), got {vec.shape}"

        # --- Append to temporal buffer ---
        self.buffer.append(vec)   # deque of 1-D arrays

        # --- Build sequence (SEQ_LEN, N_FEATURE) ---
        buf_list = list(self.buffer)
        n_pad    = SEQ_LEN - len(buf_list)
        seq      = np.stack(
            [self._pad] * n_pad + buf_list,
            axis=0
        ).astype(np.float32)      # shape: (SEQ_LEN, N_FEATURE) — guaranteed

        # Development-time tripwire (keep until full pipeline is stable)
        assert seq.shape == (SEQ_LEN, N_FEATURE), \
            f"[PERCEPTION] process_frame output shape mismatch: {seq.shape}"

        return seq

    # ----------------------------------------------------------
    def _encode_perception(self, intent_probs, certainty, objects, interactions,
                           joints_visible, conf, prev_urgency,
                           human_distance, task_phase) -> np.ndarray:
        """Encode perception features → (N_FEATURE,) float32 vector."""
        v = np.zeros(N_FEATURE, dtype=np.float32)

        v[0:12] = intent_probs.clip(0.0, 1.0)

        cert_labels = ["certain", "probable", "uncertain", "unknown"]
        if certainty in cert_labels:
            v[12 + cert_labels.index(certainty)] = 1.0

        urg_labels = ["low", "medium", "high"]
        if prev_urgency in urg_labels:
            v[16 + urg_labels.index(prev_urgency)] = 1.0

        cobot_objects = ["tool", "part", "assembly", "container", "control_panel",
                         "safety_barrier", "emergency_button", "workpiece", "fixture", "document"]
        obj_set = set(objects)
        for i, obj in enumerate(cobot_objects):
            v[19 + i] = 1.0 if obj in obj_set else 0.0

        for i, jname in enumerate(["l_wrist", "r_wrist", "l_ankle", "r_ankle", "nose"]):
            v[29 + i] = 1.0 if any(ia["joint"] == jname for ia in interactions) else 0.0

        dist_bucket = 0 if human_distance < 0.5 else 1 if human_distance < 1.5 else 2
        v[34] = dist_bucket / 2.0

        phase_map = {"setup": 0, "execute": 1, "handover": 2, "cleanup": 3}
        if task_phase in phase_map:
            v[35] = phase_map[task_phase] / 3.0

        v[36] = min(joints_visible / 33.0, 1.0)
        v[37] = float(conf)
        v[38] = 1.0 if joints_visible >= 15 else 0.0
        v[39] = 1.0 if human_distance < 1.0 else 0.0

        return v


# ============================================================
# MAIN INFERENCE LOOP  (Edge-Optimized)
# ============================================================
def run_edge_inference(cfg: InferenceConfig):
    """Main inference loop with edge optimizations."""

    engine     = EdgeInferenceEngine(cfg)
    perception = EdgePerceptionPipeline(cfg.camera_width, cfg.camera_height)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[WARN] Camera not available, using mock perception")
        cap = None

    print(f"\n[INFERENCE] Starting edge-optimized inference")
    print(f"  Target latency: ≤{cfg.timeout_ms}ms | Fallback: {cfg.fallback_action}")
    if cfg.profile:
        print(f"  Profiling enabled → metrics saved to {cfg.metrics_path}")
    print("  Press 'q' to quit, 'p' to toggle profiling\n")

    frame_count    = 0
    profile_toggle = cfg.profile

    try:
        while True:
            frame_start = time.time()

            # ── Capture frame (or mock) ───────────────────────
            if cap is not None:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue
                frame = cv2.resize(frame, (cfg.camera_width, cfg.camera_height))
            else:
                frame = np.random.randint(0, 255,
                                          (cfg.camera_height, cfg.camera_width, 3),
                                          dtype=np.uint8)

            # ── Layer 1: perception → (SEQ_LEN, N_FEATURE) ───
            perception_vec = perception.process_frame(frame)

            # ── Layer 2+3: engine + model ─────────────────────
            result = engine.infer_with_timeout(perception_vec)

            # ── Decode predictions ────────────────────────────
            action_idx  = int(result["action_probs"].argmax())
            urgency_idx = int(result["urgency_probs"].argmax())
            intent_idx  = int(result["intent_probs"].argmax())

            action_name  = result.get("action_name",  ACTION_NAMES[action_idx])
            urgency_name = result.get("urgency_name",  URGENCY_NAMES[urgency_idx])
            intent_name  = result.get("intent_name",   INTENT_NAMES[intent_idx])

            # ── Display (every 5 frames) ──────────────────────
            if frame_count % 5 == 0:
                fallback_tag = " [FALLBACK]" if result.get("fallback") else ""
                print(f"\r[Frame {frame_count}] {action_name} | {urgency_name} urgency | "
                      f"{intent_name}{fallback_tag} | "
                      f"{result.get('latency_ms', 0):.1f}ms", end="", flush=True)

                if cfg.profile:
                    print(f" | sparse={result.get('sparse_attention', 'full')}, "
                          f"early_exit={result.get('early_exit') is not None}, "
                          f"mem={result.get('memory_mb', 0):.1f}MB", end="")

            # ── Keypress handling ─────────────────────────────
            key = cv2.waitKey(1) & 0xFF if cap is not None else -1
            if key == ord('q'):
                break
            elif key == ord('p'):
                profile_toggle = not profile_toggle
                cfg.profile    = profile_toggle
                print(f"\n[PROFILE] Toggled: {'ON' if profile_toggle else 'OFF'}")

            # ── Frame-rate control ────────────────────────────
            frame_time      = (time.time() - frame_start) * 1000
            target_ms       = 1000.0 / cfg.perception_fps_target
            if frame_time < target_ms:
                time.sleep((target_ms - frame_time) / 1000.0)

            frame_count += 1

    except KeyboardInterrupt:
        print("\n[INFERENCE] Interrupted by user")

    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

        if cfg.export_metrics:
            engine._export_metrics()

        print(f"\n[COMPLETE] Processed {frame_count} frames")
        if engine.metrics_buffer:
            latencies = [m["latency_ms"] for m in engine.metrics_buffer]
            print(f"  Avg latency: {np.mean(latencies):.1f}±{np.std(latencies):.1f}ms")
            print(f"  P95 latency: {np.percentile(latencies, 95):.1f}ms")
            print(f"  Fallback rate: "
                  f"{np.mean([m['fallback_applied'] for m in engine.metrics_buffer])*100:.1f}%")


# ============================================================
# CLI INTERFACE
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Edge-Optimized Cobot Inference")
    parser.add_argument("--model",          type=str,   default="trained_edge_model.npz")
    parser.add_argument("--profile",        action="store_true")
    parser.add_argument("--quantize",       action="store_true")
    parser.add_argument("--sparse",         type=str,   choices=["local", "strided", "full"])
    parser.add_argument("--urgency",        type=str,   default="medium",
                        choices=["low", "medium", "high"])
    parser.add_argument("--timeout_ms",     type=float, default=50.0)
    parser.add_argument("--export_metrics", action="store_true")
    parser.add_argument("--metrics_path",   type=str,   default="edge_inference_metrics.json")

    args = parser.parse_args()

    cfg = InferenceConfig(
        model_path      = args.model,
        profile         = args.profile,
        force_quantized = args.quantize,
        sparse_attention= args.sparse,
        urgency_hint    = args.urgency,
        timeout_ms      = args.timeout_ms,
        export_metrics  = args.export_metrics,
        metrics_path    = args.metrics_path,
    )

    run_edge_inference(cfg)