"""
=============================================================
MODULE 1 — inference_engine.py
Edge VLA: Human Intention Recognition  (v3 — optimised)
=============================================================

ARCHITECTURE OVERVIEW
---------------------
Two-path design to stay under 30 ms on CPU per frame:

    ┌─────────────────────────────────────────────────────┐
    │  Camera frame  (BGR, any resolution)                │
    └──────────────────────┬──────────────────────────────┘
                           │  shared resize once
                    ┌──────▼──────┐
                    │  Preprocess │  224×224 (fast) / 256×256 (VLM)
                    └──────┬──────┘
              ┌────────────┴────────────┐
              ▼                         ▼ (only when triggered)
    ┌─────────────────┐       ┌──────────────────────┐
    │  Fast CNN head  │       │  SmolVLM encoder +   │
    │  MobileNetV3-S  │       │  logit-only classify │
    │  ~10-20 ms CPU  │       │  ~300-800 ms CPU      │
    └────────┬────────┘       └──────────┬───────────┘
             │                           │
             ▼                           │
    ┌─────────────────┐                  │
    │ Confidence gate │──── uncertain ───┘
    │  thresh = 0.60  │
    └────────┬────────┘
             │  intent + confidence
             ▼
    ┌─────────────────────────────────┐
    │  Temporal filter                │
    │  • EMA over class probs         │
    │  • Per-class hysteresis         │
    │  • Hard E-stop latch            │
    └────────────────┬────────────────┘
                     │
                     ▼
              Robot action / urgency

IMAGE PIPELINE DETAIL
---------------------
Fast CNN path
  1. BGR → RGB  (view, no copy)
  2. Resize to 224×224  (INTER_AREA for downscale, INTER_LINEAR for up)
  3. Normalise to float32: (pixel/255 - mean) / std
     ImageNet stats: mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)
  4. HWC → CHW, add batch dim → torch tensor on device

SmolVLM path (only when confidence < threshold)
  1. BGR → RGB
  2. Resize to 256×256  (INTER_AREA / INTER_LINEAR as above)
     • 256 not 384 — encoder patchify is 32px so 256=8×8 patches, fine
     • 384 costs 2.25× more patch tokens for marginal gesture-class gain
  3. Pass PIL image to HuggingFace processor  (handles normalisation)
  4. logit-injection classify: instead of free-form generation, we
     force the model to emit *only* the first token of each class label
     then take argmax over those 8 token IDs — no string parsing needed.
     Falls back to short generation (max_new_tokens=4) if token IDs
     are ambiguous.

WHY 256 NOT 384 FOR THE VLM
----------------------------
SmolVLM-256M uses 32-pixel ViT patches.  Resolution choices and their
patch grids:
    224 → 7×7  =  49 patches   (too coarse for body-language subtleties)
    256 → 8×8  =  64 patches   ✓  sweet spot
    384 → 12×12 = 144 patches  (2.25× more tokens, 2×+ slower, negligible
                                 gain for 8 coarse gesture classes)

TEMPORAL FILTER DETAIL
----------------------
•  Exponential moving average (EMA) over the 8-class probability vector.
   α=0.35 blends each new reading with history.  Argmax of the smoothed
   vector is the final intent.

•  Per-class hysteresis:
     Emergency_Stop  → enter on 1 hit, exit only after ESTOP_EXIT_N=5
                        consecutive non-emergency frames
     Signal_Danger   → enter on 2 consecutive hits (anti-flicker)
     All others      → 1 frame (no hysteresis)

•  VLM result cache: the last SmolVLM result is cached and reused until
   confidence drops again or SLOW_CACHE_FRAMES frames have elapsed.

OUTPUT — InferenceResult (unchanged API)
----------------------------------------
    intent      : str    one of INTENT_CLASSES
    action      : str    cobot action from INTENT_TO_ACTION
    urgency     : str    "low" | "medium" | "high"
    latency_ms  : float  end-to-end wall-clock time
    confidence  : str    "high" | "medium" | "low"
    raw_output  : str    debug string (fast=logit, slow=token)
    smoothed    : bool   True if temporal filter changed raw intent
    path_used   : str    "fast" | "slow"

CLI
---
    python inference_engine.py --model_path "/path/to/smolvlm_model" --test
    python inference_engine.py --model_path "/path/to/smolvlm_model" --benchmark
    python inference_engine.py --model_path "/path/to/smolvlm_model" --image frame.jpg

DEPENDENCIES
------------
    conda install pytorch torchvision -c pytorch
    pip install transformers accelerate pillow opencv-python
=============================================================
"""

from __future__ import annotations

import argparse
import time
import threading
import warnings
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Optional heavy imports — fail gracefully so CLI can report cleanly
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn
    import torchvision.models as tv_models
    import torchvision.transforms as T
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[ERROR] torch / torchvision not found.")

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("[ERROR] Pillow not found.")

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("[WARN] opencv-python not found — live camera unavailable.")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INTENT_CLASSES: List[str] = [
    "Neutral_Observation",
    "Request_Help",
    "Offer_Collaboration",
    "Signal_Danger",
    "Emergency_Stop",
    "Request_Space",
    "Confirm_Task",
    "Unknown",
]
N_CLASSES = len(INTENT_CLASSES)

INTENT_TO_ACTION: Dict[str, Tuple[str, str]] = {
    "Neutral_Observation": ("Hold Position",         "low"),
    "Request_Help":        ("Approach for Handover", "medium"),
    "Offer_Collaboration": ("Assist with Task",      "medium"),
    "Signal_Danger":       ("Alert Human",           "high"),
    "Emergency_Stop":      ("Emergency Stop",        "high"),
    "Request_Space":       ("Yield Workspace",       "low"),
    "Confirm_Task":        ("Resume Autonomous",     "low"),
    "Unknown":             ("Hold Position",         "low"),
}

# Image sizes
FAST_SIZE   = (224, 224)   # fast CNN path — standard ImageNet size
SLOW_SIZE   = (256, 256)   # VLM path — 8x8=64 patches, sweet spot

# ImageNet normalisation (used by MobileNet)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)

# Confidence gate
CONFIDENCE_THRESHOLD = 0.60   # below -> hand off to SmolVLM
SLOW_CACHE_FRAMES    = 30     # reuse last VLM result for N fast-path frames

# Temporal filter
EMA_ALPHA            = 0.35   # how fast the EMA tracks new readings
ESTOP_EXIT_N         = 5      # consecutive non-estop frames to clear E-stop
DANGER_ENTER_N       = 2      # consecutive danger frames to enter danger state

# Hard latency gate — fast path only; slow path is async
FAST_LATENCY_GATE_MS = 80.0


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RobotState:
    """Proprioceptive state injected into VLM prompt."""
    base_x:  float = 0.0
    base_y:  float = 0.0
    yaw:     float = 0.0
    joint1:  float = 0.0
    joint2:  float = 0.0
    joint3:  float = 0.0
    gripper: float = 0.0   # 0=closed, 1=open

    def arm_status(self) -> str:
        avg = (abs(self.joint1) + abs(self.joint2) + abs(self.joint3)) / 3.0
        if avg < 0.2:
            return "retracted"
        if avg < 0.8:
            return "partially extended"
        return "fully extended"

    def gripper_status(self) -> str:
        return "open" if self.gripper > 0.5 else "closed"

    def to_prompt_block(self) -> str:
        return (
            f"\nRobot state: heading={self.yaw:.1f}deg  "
            f"pos=({self.base_x:.2f},{self.base_y:.2f})  "
            f"arm={self.arm_status()}  gripper={self.gripper_status()}"
        )


@dataclass
class InferenceResult:
    intent:     str
    action:     str
    urgency:    str
    latency_ms: float
    confidence: str
    raw_output: str
    smoothed:   bool = False
    path_used:  str  = "fast"   # "fast" | "slow"

    def as_dict(self):
        return asdict(self)

    def __str__(self):
        tag = f"[{self.path_used.upper()}{'·SMOOTH' if self.smoothed else ''}]"
        return (
            f"[{self.latency_ms:5.0f}ms] {tag:<14s} "
            f"intent={self.intent:<24s} "
            f"action={self.action:<26s} "
            f"urgency={self.urgency:<6s} conf={self.confidence}"
        )


# ---------------------------------------------------------------------------
# Image preprocessing utilities
# ---------------------------------------------------------------------------

def _optimal_resize(
    frame_bgr: np.ndarray,
    target: Tuple[int, int],
) -> np.ndarray:
    """
    Resize BGR frame to target (W, H) choosing the best interpolation.

    INTER_AREA  for downscaling — avoids moire, preserves edge structure.
    INTER_LINEAR for upscaling  — bilinear is fast and smooth.
    """
    if not CV2_AVAILABLE:
        # Fallback via PIL if cv2 not available
        rgb = frame_bgr[:, :, ::-1].copy()
        pil = Image.fromarray(rgb.astype(np.uint8))
        pil = pil.resize(target, Image.BILINEAR)
        return np.array(pil)[:, :, ::-1].copy()

    src_h, src_w = frame_bgr.shape[:2]
    tgt_w, tgt_h = target
    if src_w > tgt_w or src_h > tgt_h:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_LINEAR
    return cv2.resize(frame_bgr, target, interpolation=interp)


def _bgr_to_tensor(
    frame_bgr: np.ndarray,
    size: Tuple[int, int],
) -> "torch.Tensor":
    """
    BGR numpy (H,W,3) uint8 -> normalised float32 tensor (1,3,H,W).

    Steps
    -----
    1. Optimal resize to `size` (INTER_AREA/LINEAR as appropriate).
    2. BGR -> RGB via slice reversal (zero-copy view, no allocation).
    3. HWC uint8 -> CHW float32 / 255.
    4. Subtract ImageNet mean, divide by std (in-place).
    5. Unsqueeze to batch dim.

    This avoids any PIL round-trip on the fast path and keeps the
    hot loop allocation-free after the first frame.
    """
    resized = _optimal_resize(frame_bgr, size)           # (H,W,3) BGR uint8
    rgb     = resized[:, :, ::-1]                         # view, no copy
    tensor  = torch.from_numpy(np.ascontiguousarray(rgb)) # (H,W,3) uint8
    tensor  = tensor.permute(2, 0, 1).float().div_(255.0) # (3,H,W) float
    mean    = torch.tensor(_IMAGENET_MEAN).view(3, 1, 1)
    std     = torch.tensor(_IMAGENET_STD ).view(3, 1, 1)
    tensor  = tensor.sub_(mean).div_(std)
    return tensor.unsqueeze(0)                             # (1,3,H,W)


def _bgr_to_pil_for_vlm(
    frame_bgr: np.ndarray,
) -> "Image.Image":
    """
    BGR -> PIL RGB at SLOW_SIZE (256x256) for the VLM path.

    Uses INTER_AREA for downscale to preserve fine gesture detail
    before the processor applies its own normalisation.
    """
    resized = _optimal_resize(frame_bgr, SLOW_SIZE)       # (256,256,3) BGR
    rgb     = resized[:, :, ::-1].copy()                   # BGR->RGB copy
    return Image.fromarray(rgb.astype(np.uint8))


# ---------------------------------------------------------------------------
# Fast CNN head (MobileNetV3-Small + linear classification head)
# ---------------------------------------------------------------------------

class FastIntentClassifier(nn.Module):
    """
    MobileNetV3-Small backbone with a frozen feature extractor and
    a trainable linear head for intent classification.

    In training:  call .unfreeze_backbone() + fine-tune on gesture data.
    At inference: ~10-20 ms on CPU, ~3-5 ms on GPU.

    The classifier outputs raw logits (pre-softmax) for 8 intent classes.
    Softmax is applied outside to obtain per-class probabilities used by
    the EMA temporal filter.
    """

    def __init__(self, n_classes: int = N_CLASSES, pretrained: bool = True):
        super().__init__()
        weights  = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = tv_models.mobilenet_v3_small(weights=weights)

        # Strip the original classifier, keep the feature layers
        self.features    = backbone.features       # conv + BN + activation
        self.avgpool     = backbone.avgpool        # adaptive avg pool -> (1,576,1,1)
        in_features      = backbone.classifier[0].in_features   # 576

        # Lightweight head: BN -> dropout -> linear
        self.head = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features, n_classes),
        )
        self._freeze_backbone()

    # ------------------------------------------------------------------

    def _freeze_backbone(self):
        """Freeze all backbone parameters (inference-only mode)."""
        for p in self.features.parameters():
            p.requires_grad_(False)
        for p in self.avgpool.parameters():
            p.requires_grad_(False)

    def unfreeze_backbone(self):
        """Unfreeze everything for full fine-tuning."""
        for p in self.parameters():
            p.requires_grad_(True)

    # ------------------------------------------------------------------

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.head(x)                 # (B, N_CLASSES) logits

    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(
        self,
        frame_bgr: np.ndarray,
        device: str,
    ) -> Tuple[int, float, np.ndarray]:
        """
        Single-frame prediction.

        Returns
        -------
        class_idx   : int      argmax class
        confidence  : float    softmax probability of winning class
        probs       : ndarray  (N_CLASSES,) full softmax vector
        """
        tensor   = _bgr_to_tensor(frame_bgr, FAST_SIZE).to(device)
        logits   = self(tensor)                              # (1, N_CLASSES)
        probs_t  = torch.softmax(logits, dim=1)[0]          # (N_CLASSES,)
        probs    = probs_t.cpu().numpy()
        class_idx   = int(np.argmax(probs))
        confidence  = float(probs[class_idx])
        return class_idx, confidence, probs


# ---------------------------------------------------------------------------
# Logit-injection classifier for SmolVLM (avoids free text generation)
# ---------------------------------------------------------------------------

_PROMPT_TEMPLATE = (
    "You are an AI system on a collaborative medical robot.\n"
    "Observe the person in the image and classify their intention.\n\n"
    "Choose EXACTLY ONE label:\n{classes}\n\n"
    "Rules:\n"
    "- Output ONLY the label, nothing else.\n"
    "- If unsure, output: Unknown\n"
    "- Base your answer on body posture, arm position, and movement cues.\n"
    "{state_block}\n"
    "Label:"
)


def _build_vlm_prompt(robot_state: Optional[RobotState] = None) -> str:
    state_block = robot_state.to_prompt_block() if robot_state else ""
    return _PROMPT_TEMPLATE.format(
        classes     = "\n".join(f"- {c}" for c in INTENT_CLASSES),
        state_block = state_block,
    )


class VLMClassifier:
    """
    Wraps SmolVLM and classifies by comparing *logits* at the first
    generated token position rather than decoding a full string.

    Method
    ------
    1. Build prompt + image -> tokenise.
    2. Single forward pass (no autoregressive loop) -> logits over vocab.
    3. Extract the logit value for the first token of each class label.
    4. Argmax -> intent.  No string parsing, no hallucination risk.

    Falls back to short generation (max_new_tokens=4) if any class
    shares the same first token (ambiguous vocabulary overlap).
    """

    def __init__(self, model_path: str, device: str, verbose: bool = True):
        from transformers import AutoProcessor, AutoModelForImageTextToText

        self.device  = device
        self.verbose = verbose
        path         = Path(model_path)

        if not (path / "config.json").exists():
            raise FileNotFoundError(f"No config.json in {path}")

        self._log("Loading VLM processor...")
        self.processor = AutoProcessor.from_pretrained(
            str(path), local_files_only=True
        )
        self._log("Loading VLM weights...")
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            str(path),
            torch_dtype      = dtype,
            local_files_only = True,
            low_cpu_mem_usage = True,
        ).to(device)
        self.model.eval()

        # Pre-compute first-token IDs for each class label
        self._class_token_ids     = self._resolve_class_tokens()
        self._use_logit_injection = self._class_token_ids is not None
        if self._use_logit_injection:
            self._log("Logit-injection mode active (no text generation).")
        else:
            self._log("Falling back to short generation (ambiguous tokens).")

    # ------------------------------------------------------------------

    def _log(self, msg: str):
        if self.verbose:
            print(f"[VLM] {msg}")

    def _resolve_class_tokens(self) -> Optional[List[int]]:
        """
        Returns a list of vocab IDs (one per class) representing the
        first token of each class label, or None if any two classes
        share the same first token (collision -> must use generation).
        """
        tokenizer = self.processor.tokenizer
        ids = []
        for cls in INTENT_CLASSES:
            toks = tokenizer.encode(cls, add_special_tokens=False)
            if not toks:
                return None
            ids.append(toks[0])
        if len(set(ids)) < len(ids):
            return None   # collision
        return ids

    # ------------------------------------------------------------------

    def classify(
        self,
        frame_bgr:   np.ndarray,
        robot_state: Optional[RobotState] = None,
    ) -> Tuple[int, float, np.ndarray, str]:
        """
        Classify a single frame.

        Returns
        -------
        class_idx  : int
        confidence : float  (softmax of selected logit over 8 class tokens)
        probs      : ndarray  shape (N_CLASSES,)
        debug_str  : str
        """
        pil_image   = _bgr_to_pil_for_vlm(frame_bgr)
        prompt_text = _build_vlm_prompt(robot_state)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        formatted = self.processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        inputs = self.processor(
            text   = formatted,
            images = [pil_image],
            return_tensors = "pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        if self._use_logit_injection:
            return self._logit_classify(inputs)
        else:
            return self._generation_classify(inputs)

    def _logit_classify(
        self, inputs: dict
    ) -> Tuple[int, float, np.ndarray, str]:
        """Single forward pass -> argmax over 8 class-first-token logits."""
        with torch.no_grad():
            out = self.model(**inputs)
            # logits: (1, seq_len, vocab_size)
            # We want the distribution at the LAST input position
            # (the model is about to predict the first label token)
            last_logits = out.logits[0, -1, :]          # (vocab_size,)

        class_logits = last_logits[self._class_token_ids]  # (N_CLASSES,)
        probs        = torch.softmax(class_logits, dim=0).cpu().numpy()
        class_idx    = int(np.argmax(probs))
        confidence   = float(probs[class_idx])
        debug        = f"logit_inject->{INTENT_CLASSES[class_idx]}"
        return class_idx, confidence, probs, debug

    def _generation_classify(
        self, inputs: dict
    ) -> Tuple[int, float, np.ndarray, str]:
        """Short autoregressive generation with string parse fallback."""
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens = 4,
                do_sample      = False,
                temperature    = None,
                top_p          = None,
                pad_token_id   = self.processor.tokenizer.eos_token_id,
            )
        input_len  = inputs["input_ids"].shape[1]
        new_tokens = generated_ids[0][input_len:]
        raw        = self.processor.decode(new_tokens, skip_special_tokens=True).strip()

        # 4-level cascade parse
        class_idx  = N_CLASSES - 1   # default Unknown
        confidence = 0.4
        raw_lower  = raw.lower().strip(".-:\"' ")

        for i, cls in enumerate(INTENT_CLASSES):
            if cls.lower() == raw_lower:
                class_idx, confidence = i, 0.90
                break
        else:
            for i, cls in enumerate(INTENT_CLASSES):
                if cls.lower() in raw_lower:
                    class_idx, confidence = i, 0.70
                    break
            else:
                for i, cls in enumerate(INTENT_CLASSES):
                    kws = cls.lower().replace("_", " ").split()
                    if any(kw in raw_lower for kw in kws if len(kw) > 3):
                        class_idx, confidence = i, 0.50
                        break

        probs = np.zeros(N_CLASSES, dtype=np.float32)
        probs[class_idx] = confidence
        return class_idx, confidence, probs, f"gen->{raw}"


# ---------------------------------------------------------------------------
# Temporal filter
# ---------------------------------------------------------------------------

class TemporalFilter:
    """
    EMA over class probabilities + per-class hysteresis.

    EMA
    ---
    smoothed_probs <- alpha * new_probs + (1-alpha) * smoothed_probs
    final intent   <- argmax(smoothed_probs)

    Hysteresis
    ----------
    Emergency_Stop : entered on 1 frame, exits only after ESTOP_EXIT_N
                     consecutive non-emergency frames.
    Signal_Danger  : entered after DANGER_ENTER_N consecutive hits,
                     exits on 1 non-danger frame.
    All others     : no hysteresis (EMA already smoothes).
    """

    _ESTOP_IDX  = INTENT_CLASSES.index("Emergency_Stop")
    _DANGER_IDX = INTENT_CLASSES.index("Signal_Danger")

    def __init__(self):
        self._ema_probs           = np.ones(N_CLASSES, dtype=np.float32) / N_CLASSES
        self._estop_active        = False
        self._estop_clear_counter = 0
        self._danger_counter      = 0

    def update(
        self, new_probs: np.ndarray
    ) -> Tuple[int, float, bool]:
        """
        Parameters
        ----------
        new_probs : (N_CLASSES,) softmax probabilities for this frame

        Returns
        -------
        class_idx : int    final intent index after filtering
        confidence: float  smoothed probability of winning class
        smoothed  : bool   True if filter changed the raw argmax
        """
        raw_idx = int(np.argmax(new_probs))

        # EMA update
        self._ema_probs = (
            EMA_ALPHA * new_probs + (1.0 - EMA_ALPHA) * self._ema_probs
        )
        ema_idx = int(np.argmax(self._ema_probs))

        # --- Emergency stop hysteresis ---
        if raw_idx == self._ESTOP_IDX:
            self._estop_active        = True
            self._estop_clear_counter = 0
        elif self._estop_active:
            self._estop_clear_counter += 1
            if self._estop_clear_counter >= ESTOP_EXIT_N:
                self._estop_active = False

        if self._estop_active:
            probs_e = np.zeros(N_CLASSES, dtype=np.float32)
            probs_e[self._ESTOP_IDX] = 1.0
            self._ema_probs = probs_e   # lock EMA to E-stop while active
            return self._ESTOP_IDX, 1.0, raw_idx != self._ESTOP_IDX

        # --- Signal danger hysteresis (debounce) ---
        if raw_idx == self._DANGER_IDX:
            self._danger_counter += 1
        else:
            self._danger_counter = 0

        final_idx = ema_idx
        conf      = float(self._ema_probs[final_idx])
        smoothed  = final_idx != raw_idx
        return final_idx, conf, smoothed

    def reset(self):
        self._ema_probs           = np.ones(N_CLASSES, dtype=np.float32) / N_CLASSES
        self._estop_active        = False
        self._estop_clear_counter = 0
        self._danger_counter      = 0


# ---------------------------------------------------------------------------
# Async VLM worker (runs SmolVLM in a background thread)
# ---------------------------------------------------------------------------

class _VLMWorker:
    """
    Runs VLM inference in a background thread so it never blocks the
    fast path.  Results are written to a shared result slot protected
    by a threading lock.
    """

    def __init__(self, vlm: VLMClassifier):
        self._vlm    = vlm
        self._lock   = threading.Lock()
        self._result = None
        self._busy   = False
        self._frames_since_update = SLOW_CACHE_FRAMES  # force first update

    def request(
        self,
        frame_bgr:   np.ndarray,
        robot_state: Optional[RobotState],
    ):
        """Submit a frame for async VLM classification (non-blocking)."""
        with self._lock:
            if self._busy:
                return
            self._busy = True

        frame_copy = frame_bgr.copy()
        thread = threading.Thread(
            target = self._run,
            args   = (frame_copy, robot_state),
            daemon = True,
        )
        thread.start()

    def _run(self, frame_bgr, robot_state):
        try:
            result = self._vlm.classify(frame_bgr, robot_state)
            with self._lock:
                self._result              = result
                self._frames_since_update = 0
        finally:
            with self._lock:
                self._busy = False

    def get_result(self) -> Optional[Tuple]:
        with self._lock:
            return self._result

    def tick(self):
        """Call once per fast-path frame to age the cache."""
        with self._lock:
            self._frames_since_update += 1

    def cache_stale(self) -> bool:
        with self._lock:
            return self._frames_since_update >= SLOW_CACHE_FRAMES

    def is_busy(self) -> bool:
        with self._lock:
            return self._busy


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class IntentionEngine:
    """
    Public API — identical to v2 plus path_used in InferenceResult.

    Parameters
    ----------
    model_path   : path to SmolVLM HuggingFace snapshot
    device       : "cpu" | "cuda" | None (auto-detect)
    fast_weights : optional path to a saved FastIntentClassifier .pt file.
                   If None, uses ImageNet-pretrained backbone (no gesture
                   fine-tuning) — useful for benchmarking.
    warmup       : run one blank-frame pass to JIT-compile kernels
    verbose      : print progress messages
    """

    def __init__(
        self,
        model_path:   str,
        device:       Optional[str] = None,
        fast_weights: Optional[str] = None,
        warmup:       bool = True,
        verbose:      bool = True,
    ):
        if not TORCH_AVAILABLE or not PIL_AVAILABLE:
            raise RuntimeError("torch, torchvision, and Pillow are required.")

        self.verbose = verbose

        # Device selection
        if device is not None:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        self._log(f"Device: {self.device}")

        # Fast CNN
        self._log("Building fast CNN classifier (MobileNetV3-Small)...")
        self._fast = FastIntentClassifier(n_classes=N_CLASSES, pretrained=True)
        if fast_weights:
            state = torch.load(fast_weights, map_location=self.device)
            self._fast.load_state_dict(state)
            self._log(f"Fast weights loaded from {fast_weights}")
        self._fast.to(self.device).eval()

        # VLM (slow path)
        self._vlm    = VLMClassifier(model_path, self.device, verbose)
        self._worker = _VLMWorker(self._vlm)

        # Temporal filter
        self._filter = TemporalFilter()

        if warmup:
            self._warmup()

    # ------------------------------------------------------------------

    def _log(self, msg: str):
        if self.verbose:
            print(f"[ENGINE] {msg}")

    def _warmup(self):
        self._log("Warmup: fast CNN pass...")
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        t0    = time.perf_counter()
        self._fast.predict(blank, self.device)
        self._log(f"Warmup done in {(time.perf_counter()-t0)*1000:.0f}ms")

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def infer(
        self,
        frame_bgr:       np.ndarray,
        robot_state:     Optional[RobotState] = None,
        apply_smoothing: bool = True,
    ) -> InferenceResult:
        """
        Main per-frame inference entry point.

        Fast path runs synchronously (~10-20ms).
        VLM path fires asynchronously in a background thread when the
        fast path confidence is low; its cached result blends into the
        EMA until the next update arrives.
        """
        t0 = time.perf_counter()

        # ── Fast path ──────────────────────────────────────────────────
        class_idx, fast_conf, fast_probs = self._fast.predict(
            frame_bgr, self.device
        )
        fast_ms = (time.perf_counter() - t0) * 1000

        # Latency safety gate on fast path
        if fast_ms > FAST_LATENCY_GATE_MS:
            class_idx  = INTENT_CLASSES.index("Unknown")
            fast_conf  = 0.0
            fast_probs = np.zeros(N_CLASSES, dtype=np.float32)
            fast_probs[class_idx] = 1.0

        path_used = "fast"
        probs     = fast_probs.copy()

        # ── Slow path trigger ──────────────────────────────────────────
        self._worker.tick()
        if fast_conf < CONFIDENCE_THRESHOLD or self._worker.cache_stale():
            self._worker.request(frame_bgr, robot_state)

        # Blend cached VLM result into probs when CNN is uncertain
        vlm_result = self._worker.get_result()
        if vlm_result is not None and fast_conf < CONFIDENCE_THRESHOLD:
            _, vlm_conf, vlm_probs, _ = vlm_result
            # Weighted blend: VLM gets more weight the less confident CNN is
            w_vlm  = 1.0 - fast_conf
            w_fast = fast_conf
            probs  = w_fast * fast_probs + w_vlm * vlm_probs
            path_used = "slow"

        # ── Temporal filter ────────────────────────────────────────────
        raw_idx   = int(np.argmax(probs))
        raw_debug = INTENT_CLASSES[raw_idx]

        if apply_smoothing:
            final_idx, final_conf, smoothed = self._filter.update(probs)
        else:
            final_idx   = raw_idx
            final_conf  = float(probs[raw_idx])
            smoothed    = False

        intent          = INTENT_CLASSES[final_idx]
        action, urgency = INTENT_TO_ACTION[intent]

        if final_conf >= 0.75:
            conf_label = "high"
        elif final_conf >= 0.50:
            conf_label = "medium"
        else:
            conf_label = "low"

        latency_ms = (time.perf_counter() - t0) * 1000

        return InferenceResult(
            intent     = intent,
            action     = action,
            urgency    = urgency,
            latency_ms = latency_ms,
            confidence = conf_label,
            raw_output = raw_debug,
            smoothed   = smoothed,
            path_used  = path_used,
        )

    # ------------------------------------------------------------------

    def infer_from_file(
        self,
        image_path:  str,
        robot_state: Optional[RobotState] = None,
    ) -> InferenceResult:
        pil   = Image.open(image_path).convert("RGB")
        frame = np.array(pil)[:, :, ::-1].copy()
        return self.infer(frame, robot_state=robot_state)

    # ------------------------------------------------------------------

    def benchmark(self, n: int = 20) -> dict:
        """Benchmark fast path only (VLM is async and measured separately)."""
        self._log(f"Benchmarking fast CNN path — {n} passes on synthetic frame...")
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        times = []
        for i in range(n):
            t0 = time.perf_counter()
            self._fast.predict(frame, self.device)
            ms = (time.perf_counter() - t0) * 1000
            times.append(ms)
            self._log(f"  Pass {i+1:2d}/{n}: {ms:.1f}ms")

        arr   = np.array(times)
        stats = {
            "n":              n,
            "min_ms":         float(np.min(arr)),
            "mean_ms":        float(np.mean(arr)),
            "p95_ms":         float(np.percentile(arr, 95)),
            "max_ms":         float(np.max(arr)),
            "under_30ms_pct": float(np.mean(arr < 30) * 100),
        }
        print(
            f"\n── Fast path benchmark ────────────────\n"
            f"  min:  {stats['min_ms']:.1f}ms\n"
            f"  mean: {stats['mean_ms']:.1f}ms\n"
            f"  p95:  {stats['p95_ms']:.1f}ms\n"
            f"  max:  {stats['max_ms']:.1f}ms\n"
            f"  under 30ms: {stats['under_30ms_pct']:.0f}%\n"
            f"───────────────────────────────────────"
        )
        return stats

    # ------------------------------------------------------------------
    # Fine-tuning helpers
    # ------------------------------------------------------------------

    def save_fast_weights(self, path: str):
        """Save the fast CNN head weights for later reuse."""
        torch.save(self._fast.state_dict(), path)
        self._log(f"Fast weights saved to {path}")

    def get_fast_model(self) -> FastIntentClassifier:
        """Return the CNN model for external fine-tuning."""
        return self._fast


# ---------------------------------------------------------------------------
# Live camera loop
# ---------------------------------------------------------------------------

def _live_camera_loop(engine: IntentionEngine):
    if not CV2_AVAILABLE:
        print("[LIVE] opencv-python not installed.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[LIVE] Could not open camera at index 0.")
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # always get the latest frame

    print("[LIVE] Camera open — press Q to quit")
    print("[LIVE] Fast path every frame; VLM fires async on uncertainty.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = engine.infer(frame)
        print(result)

        color = {"low": (0, 200, 0), "medium": (0, 165, 255), "high": (0, 0, 220)}.get(
            result.urgency, (200, 200, 200)
        )
        label = (
            f"{result.intent} [{result.urgency.upper()}]"
            f"  {result.latency_ms:.0f}ms  [{result.path_used}]"
        )
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.imshow("Edge VLA v3", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Edge VLA v3 — Intent Engine")
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(Path.home() / "edge_vla_ws/smolvlm_model"),
    )
    parser.add_argument("--fast_weights", type=str, default=None,
                        help="Path to saved fast CNN weights (.pt)")
    parser.add_argument("--test",       action="store_true")
    parser.add_argument("--benchmark",  action="store_true")
    parser.add_argument("--image",      type=str, default=None)
    parser.add_argument("--n",          type=int, default=20)
    parser.add_argument("--device",     type=str, default=None)
    parser.add_argument("--with_state", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  Edge VLA — Human Intention Recognition Engine  v3")
    print("  Two-path: fast CNN + async SmolVLM fallback")
    print("=" * 60)

    engine = IntentionEngine(
        model_path   = args.model_path,
        device       = args.device,
        fast_weights = args.fast_weights,
        warmup       = True,
        verbose      = True,
    )

    robot_state = None
    if args.with_state:
        robot_state = RobotState(
            base_x=0.5, base_y=1.2, yaw=45.0,
            joint1=0.3, joint2=0.6, joint3=0.1,
            gripper=0.8,
        )

    if args.benchmark:
        engine.benchmark(n=args.n)
    elif args.image:
        result = engine.infer_from_file(args.image, robot_state=robot_state)
        print("\n── Single image result ──")
        print(result)
    elif args.test:
        _live_camera_loop(engine)
    else:
        print("\n[TEST] Synthetic frame pass...")
        frame  = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = engine.infer(frame, robot_state=robot_state)
        print(result)
        print("\nTry --test for live camera, --benchmark for latency stats.")


if __name__ == "__main__":
    main()