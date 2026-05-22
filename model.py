"""
=============================================================
EDGE-OPTIMIZED TRANSFORMER FOR COBOT PERCEPTION
=============================================================
Research Focus: Memory-efficient, low-latency transformer inference
Key Optimizations:
  • Quantization-aware weights (int8/float16 support)
  • Sparse attention patterns (local + strided)
  • Early-exit branches for low-urgency cases
  • Fused layer norms + activations
  • Cache-friendly memory layout (contiguous arrays)
=============================================================
"""
import time
import numpy as np
from typing import Optional, Tuple, List
from dataclasses import dataclass

# ============================================================
# EDGE CONFIGURATION (Research Parameters)
# ============================================================
@dataclass
class EdgeConfig:
    # Model architecture
    n_feature: int = 50
    d_model: int = 64          # Keep small for edge
    n_heads: int = 4
    d_ff: int = 128
    n_layers: int = 3
    seq_len: int = 8

    # Edge optimizations
    quantize_weights: bool = True      # int8 quantization
    sparse_attention: str = "local"    # "local", "strided", "full"
    local_window: int = 3              # For local attention
    early_exit_threshold: float = 0.7  # Exit if confidence > threshold
    enable_pruning: bool = False       # Structured weight pruning

    # Memory constraints
    max_activations_mb: float = 10.0   # Limit intermediate memory
    use_inplace_ops: bool = True       # Reduce memory copies

    # Latency targets
    target_latency_ms: float = 50.0    # Max inference time budget
    dynamic_compute: bool = True       # Skip layers based on urgency

# ============================================================
# QUANTIZATION UTILITIES (Research: Post-Training Quantization)
# ============================================================
class Quantizer:
    """Simple symmetric int8 quantization for research prototyping"""

    @staticmethod
    def quantize_weights(W: np.ndarray, scale: Optional[float] = None,
                        zero_point: Optional[int] = None) -> Tuple[np.ndarray, float, int]:
        """Quantize float32 weights to int8 with symmetric scaling"""
        if scale is None:
            # Calibrate scale from weight distribution
            abs_max = np.abs(W).max()
            scale = abs_max / 127.0 if abs_max > 0 else 1.0
        if zero_point is None:
            zero_point = 0  # Symmetric quantization

        # Quantize: W_q = round(W / scale) + zero_point
        W_q = np.round(W / scale).astype(np.int8) + zero_point
        W_q = np.clip(W_q, -128, 127).astype(np.int8)
        return W_q, scale, zero_point

    @staticmethod
    def dequantize_weights(W_q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
        """Dequantize int8 back to float32 for inference"""
        return (W_q.astype(np.float32) - zero_point) * scale

    @staticmethod
    def quantize_activation(x: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
        """Quantize activations (used in QAT research)"""
        x_q = np.round(x / scale).astype(np.int8) + zero_point
        return np.clip(x_q, -128, 127).astype(np.int8)

# ============================================================
# SPARSE ATTENTION MECHANISMS (Research: Edge-Efficient Attention)
# ============================================================
def local_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray,
                   window_size: int, scale: float) -> np.ndarray:
    """
    Local attention: each token attends only to nearby tokens
    Complexity: O(seq_len * window_size * d_head) vs O(seq_len²)
    """
    seq_len, n_heads, d_head = Q.shape[0], Q.shape[1], Q.shape[2]
    output = np.zeros_like(Q)

    for h in range(n_heads):
        for i in range(seq_len):
            # Define local window [max(0, i-window), min(seq, i+window)]
            start = max(0, i - window_size)
            end = min(seq_len, i + window_size + 1)

            # Compute attention scores for local window only
            q_i = Q[i, h:h+1, :]  # [1, d_head]
            k_local = K[start:end, h:h+1, :]  # [window, d_head]
            v_local = V[start:end, h:h+1, :]  # [window, d_head]

            scores = (q_i @ k_local.squeeze(1).T) * scale  # [1, window]
            attn = np.exp(scores - scores.max())  # Stable softmax
            attn = attn / (attn.sum() + 1e-6)

            # Weighted sum of local values
            output[i, h, :] = (attn @ v_local.squeeze(1)).squeeze(0)

    return output

def strided_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray,
                     stride: int, scale: float) -> np.ndarray:
    """
    Strided attention: attend to every k-th token for global context
    Reduces complexity while maintaining long-range dependencies
    """
    seq_len, n_heads, d_head = Q.shape[0], Q.shape[1], Q.shape[2]
    output = np.zeros_like(Q)

    for h in range(n_heads):
        # Global strided keys/values
        stride_idx = np.arange(0, seq_len, stride)
        k_global = K[stride_idx, h:h+1, :]  # [seq/stride, d_head]
        v_global = V[stride_idx, h:h+1, :]

        for i in range(seq_len):
            q_i = Q[i, h:h+1, :]  # [1, d_head]

            # Attention to strided global tokens
            scores = (q_i @ k_global.squeeze(1).T) * scale
            attn = np.exp(scores - scores.max())
            attn = attn / (attn.sum() + 1e-6)

            output[i, h, :] = (attn @ v_global.squeeze(1)).squeeze(0)

    return output

# ============================================================
# FUSED OPERATIONS (Research: Reduce Memory Allocation Overhead)
# ============================================================
def fused_layer_norm_gelu(x: np.ndarray, weight: np.ndarray,
                         bias: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Fuse layer norm + GELU activation to reduce intermediate allocations
    Research note: Can be further optimized with SIMD intrinsics on edge devices
    """
    # Layer norm
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True) + eps
    x_norm = (x - mean) / std

    # Apply weight/bias and GELU in one pass
    x_scaled = x_norm * weight + bias
    # GELU approximation: 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))
    x_gelu = 0.5 * x_scaled * (1 + np.tanh(0.7978845608 * (x_scaled + 0.044715 * x_scaled**3)))

    return x_gelu

def fused_attention_projection(x: np.ndarray, Wq: np.ndarray, Wk: np.ndarray,
                             Wv: np.ndarray, n_heads: int, d_head: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fuse Q/K/V projections to reduce memory copies
    Returns reshaped tensors ready for attention computation
    """
    seq_len, d_model = x.shape
    # Single matrix multiply for all projections (more cache-friendly)
    W_qkv = np.concatenate([Wq, Wk, Wv], axis=0)  # [3*d_model, d_model]
    qkv = x @ W_qkv.T  # [seq_len, 3*d_model]

    # Split and reshape
    Q = qkv[:, :d_model].reshape(seq_len, n_heads, d_head)
    K = qkv[:, d_model:2*d_model].reshape(seq_len, n_heads, d_head)
    V = qkv[:, 2*d_model:].reshape(seq_len, n_heads, d_head)

    return Q, K, V

# ============================================================
# EARLY EXIT MECHANISM (Research: Dynamic Computation)
# ============================================================
class EarlyExitHead:
    """
    Lightweight classifier attached to intermediate layers
    Allows early termination when confidence is high
    Research: Trade-off between accuracy and latency
    """
    def __init__(self, d_model: int, n_classes: int, exit_threshold: float = 0.7):
        self.W_exit = np.random.randn(d_model, n_classes).astype(np.float32) * 0.02
        self.b_exit = np.zeros(n_classes, dtype=np.float32)
        self.threshold = exit_threshold

    def __call__(self, x: np.ndarray) -> Tuple[bool, np.ndarray, float]:
        """
        Returns: (should_exit, predicted_class, confidence)
        """
        logits = x @ self.W_exit + self.b_exit
        probs = self._stable_softmax(logits)
        confidence = float(probs.max())

        if confidence >= self.threshold:
            return True, int(probs.argmax()), confidence
        return False, None, confidence

    @staticmethod
    def _stable_softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
        x = x / temp
        e = np.exp(x - x.max())
        return e / (e.sum() + 1e-6)

# ============================================================
# EDGE TRANSFORMER LAYER (Optimized for Inference)
# ============================================================
class EdgeTransformerLayer:
    def __init__(self, cfg: EdgeConfig, layer_idx: int):
        self.cfg = cfg
        self.layer_idx = layer_idx
        d, h, ff = cfg.d_model, cfg.n_heads, cfg.d_ff

        # Initialize weights with edge-friendly scaling
        self.Wq = np.random.randn(d, d).astype(np.float32) * np.sqrt(2.0/(d+h))
        self.Wk = np.random.randn(d, d).astype(np.float32) * np.sqrt(2.0/(d+h))
        self.Wv = np.random.randn(d, d).astype(np.float32) * np.sqrt(2.0/(d+h))
        self.Wo = np.random.randn(d, d).astype(np.float32) * 0.1 / np.sqrt(layer_idx + 1)

        # FFN weights
        self.W1 = np.random.randn(d, ff).astype(np.float32) * np.sqrt(2.0/d)
        self.b1 = np.zeros(ff, dtype=np.float32)
        self.W2 = np.random.randn(ff, d).astype(np.float32) * 0.1 / np.sqrt(ff)
        self.b2 = np.zeros(d, dtype=np.float32)

        # Layer norm parameters (fused)
        self.g1 = np.ones(d, dtype=np.float32)
        self.b_ln1 = np.zeros(d, dtype=np.float32)
        self.g2 = np.ones(d, dtype=np.float32)
        self.b_ln2 = np.zeros(d, dtype=np.float32)

        # Optional early exit head (only on select layers)
        self.early_exit = EarlyExitHead(d, 10) if layer_idx in [1, 2] and cfg.dynamic_compute else None

        # Quantization parameters (initialized during calibration)
        self.q_params = {}

        if cfg.quantize_weights:
            self._quantize_weights()

    def _quantize_weights(self):
        """Apply post-training quantization to weights"""
        for name in ['Wq', 'Wk', 'Wv', 'Wo', 'W1', 'W2']:
            W = getattr(self, name)
            W_q, scale, zp = Quantizer.quantize_weights(W)
            setattr(self, f"{name}_q", W_q)
            self.q_params[name] = (scale, zp)
            # Keep float version for research comparison
            setattr(self, f"{name}_orig", W)

    def forward(self, x: np.ndarray, use_quantized: bool = True) -> Tuple[np.ndarray, Optional[Tuple[bool, int, float]]]:
        """
        Forward pass with edge optimizations
        Returns: (output, early_exit_info) where early_exit_info is (exited, class, conf) or None
        """
        cfg = self.cfg
        d_head = cfg.d_model // cfg.n_heads

        # ============ ATTENTION BLOCK (Fused + Sparse) ============
        x_norm = layer_norm(x, self.g1, self.b_ln1)

        # Choose weight version
        Wq = self.Wq_q if use_quantized and cfg.quantize_weights else self.Wq
        Wk = self.Wk_q if use_quantized and cfg.quantize_weights else self.Wk
        Wv = self.Wv_q if use_quantized and cfg.quantize_weights else self.Wv

        # Fused QKV projection
        Q, K, V = fused_attention_projection(x_norm, Wq, Wk, Wv, cfg.n_heads, d_head)

        # Sparse attention based on config
        scale = 1.0 / np.sqrt(d_head)
        if cfg.sparse_attention == "local":
            attn_out = local_attention(Q, K, V, cfg.local_window, scale)
        elif cfg.sparse_attention == "strided":
            stride = max(1, cfg.seq_len // 4)
            attn_out = strided_attention(Q, K, V, stride, scale)
        else:  # full attention (baseline)
            attn_out = full_attention(Q, K, V, scale)

        # Output projection
        Wo = self.Wo_q if use_quantized and cfg.quantize_weights else self.Wo
        actual_seq_len = attn_out.shape[0]  # seq_len+1 (CLS prepended)
        attn_out = attn_out.reshape(actual_seq_len, -1) @ Wo

        # Residual + early exit check
        x = x + attn_out

        # Check for early exit (research: latency-accuracy tradeoff)
        early_exit_info = None
        if self.early_exit is not None and cfg.dynamic_compute:
            should_exit, pred_class, conf = self.early_exit(x[0])  # Check CLS token
            if should_exit:
                early_exit_info = (True, pred_class, conf)
                return x, early_exit_info

        # ============ FFN BLOCK (Fused) ============
        x_norm2 = layer_norm(x, self.g2, self.b_ln2)

        W1 = self.W1_q if use_quantized and cfg.quantize_weights else self.W1
        W2 = self.W2_q if use_quantized and cfg.quantize_weights else self.W2

        # Fused FFN: Linear + GELU + Linear
        ff_hidden = x_norm2 @ W1 + self.b1
        ff_hidden = 0.5 * ff_hidden * (1 + np.tanh(0.7978845608 * (ff_hidden + 0.044715 * ff_hidden**3)))
        ff_out = ff_hidden @ W2 + self.b2

        return x + ff_out, early_exit_info

def layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Standard layer normalization (fallback when fused not used)"""
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True) + eps
    return g * (x - mean) / std + b

def full_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, scale: float) -> np.ndarray:
    """Standard full attention (baseline for research comparison)"""
    seq, n_heads, d_head = Q.shape[0], Q.shape[1], Q.shape[2]
    # Transpose to [n_heads, seq, d_head] for batched matmul
    Q_ = Q.transpose(1, 0, 2)  # [n_heads, seq, d_head]
    K_ = K.transpose(1, 0, 2)
    V_ = V.transpose(1, 0, 2)
    scores = (Q_ @ K_.transpose(0, 2, 1)) * scale  # [n_heads, seq, seq]
    attn = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn = attn / (attn.sum(axis=-1, keepdims=True) + 1e-6)
    out = (attn @ V_)  # [n_heads, seq, d_head]
    return out.transpose(1, 0, 2).reshape(seq, -1)  # [seq, n_heads*d_head]

# ============================================================
# MAIN EDGE TRANSFORMER MODEL
# ============================================================
class EdgeCobotTransformer:
    """
    Research model: Edge-optimized transformer for cobot perception
    Features:
      • Configurable sparsity patterns
      • Quantization-aware inference
      • Early-exit dynamic computation
      • Memory-bounded activations
    """
    def __init__(self, cfg: EdgeConfig):
        self.cfg = cfg

        # Embedding + positional encoding
        self.patch_proj = np.random.randn(cfg.n_feature, cfg.d_model).astype(np.float32) * 0.02
        self.pos_enc = self._create_pos_enc(cfg.seq_len + 1, cfg.d_model)
        self.cls_token = np.zeros((1, cfg.d_model), dtype=np.float32)

        # Transformer layers
        self.layers = [EdgeTransformerLayer(cfg, i) for i in range(cfg.n_layers)]

        # Output heads (lightweight for edge)
        self.head_action = np.random.randn(cfg.d_model, 10).astype(np.float32) * 0.02
        self.head_urgency = np.random.randn(cfg.d_model, 3).astype(np.float32) * 0.02
        self.head_intent = np.random.randn(cfg.d_model, 12).astype(np.float32) * 0.02  # Cobot intents

        # Policy retrieval (fixed projection)
        self.policy_proj = np.random.randn(10, cfg.d_model).astype(np.float32) * 0.1

        # Quantization calibration (research: can be done on-device)
        self.calibrated = False

        if cfg.quantize_weights:
            self._quantize_output_heads()

    def _create_pos_enc(self, max_len: int, d_model: int) -> np.ndarray:
        """Sinusoidal positional encoding"""
        pos = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(pos * div_term)
        pe[:, 1::2] = np.cos(pos * div_term)
        return pe.astype(np.float32)

    def _quantize_output_heads(self):
        """Quantize final classification heads"""
        for name in ['head_action', 'head_urgency', 'head_intent']:
            W = getattr(self, name)
            W_q, scale, zp = Quantizer.quantize_weights(W)
            setattr(self, f"{name}_q", W_q)
            setattr(self, f"{name}_scale", scale)
            setattr(self, f"{name}_zp", zp)

    def calibrate_quantization(self, calibration_data: List[np.ndarray]):
        """
        Research: Post-training quantization calibration
        Run on representative data to set activation scales
        """
        # Simple min-max calibration (research: can use KL-divergence for better results)
        all_activations = []

        for seq in calibration_data[:100]:  # Use subset for speed
            x = seq @ self.patch_proj + self.pos_enc[1:]
            cls = self.cls_token + self.pos_enc[[0]]
            tokens = np.concatenate([cls, x], axis=0)

            for layer in self.layers:
                tokens, _ = layer.forward(tokens, use_quantized=False)
                all_activations.append(tokens.flatten())

        # Set activation scales based on observed ranges
        if all_activations:
            all_act = np.concatenate(all_activations)
            act_max = np.abs(all_act).max()
            self.act_scale = act_max / 127.0 if act_max > 0 else 1.0
            self.act_zp = 0
            self.calibrated = True
            print(f"[CALIBRATION] Activation scale: {self.act_scale:.4f}")

    def forward(self, seq: np.ndarray, urgency_hint: str = "medium",
               use_quantized: bool = True) -> dict:
        """
        Edge-optimized forward pass
        urgency_hint: "low"/"medium"/"high" — enables dynamic layer skipping
        Returns dict with predictions and metadata for research logging
        """
        cfg = self.cfg
        start_time = time.time() if hasattr(time, 'time') else None

        # Input embedding
        x = seq @ self.patch_proj + self.pos_enc[1:]  # [seq_len, d_model]
        cls = self.cls_token + self.pos_enc[[0]]  # [1, d_model]
        tokens = np.concatenate([cls, x], axis=0)  # [seq_len+1, d_model]

        # Dynamic computation: skip layers for low-urgency cases
        layers_to_run = self.layers
        if cfg.dynamic_compute and urgency_hint == "low":
            # Research: Skip last layer for low-urgency (accuracy-latency tradeoff)
            layers_to_run = self.layers[:-1]

        # Forward through transformer
        early_exit_info = None
        for i, layer in enumerate(layers_to_run):
            tokens, exit_info = layer.forward(tokens, use_quantized=use_quantized)
            if exit_info and exit_info[0]:  # Early exit triggered
                early_exit_info = exit_info
                break

        cls_out = tokens[0]  # CLS token for classification

        # Output heads (quantized if enabled)
        def _head_forward(W, b, x, head_name):
            if cfg.quantize_weights and use_quantized and f"{head_name}_q" in dir(self):
                W_use = getattr(self, f"{head_name}_q")
                scale = getattr(self, f"{head_name}_scale", 1.0)
                zp = getattr(self, f"{head_name}_zp", 0)
                # Dequantize for computation (research: can use int8 GEMM)
                W_float = Quantizer.dequantize_weights(W_use, scale, zp)
                return x @ W_float + b
            return x @ W + b

        action_logits = _head_forward(self.head_action, np.zeros(10), cls_out, "head_action")
        urgency_logits = _head_forward(self.head_urgency, np.zeros(3), cls_out, "head_urgency")
        intent_logits = _head_forward(self.head_intent, np.zeros(12), cls_out, "head_intent")

        # Stable softmax with calibration temperature
        def _softmax(logits, temp=1.8):
            logits = logits / temp
            e = np.exp(logits - logits.max())
            return e / (e.sum() + 1e-6)

        action_probs = _softmax(action_logits)
        urgency_probs = _softmax(urgency_logits)
        intent_probs = _softmax(intent_logits)

        # Policy retrieval (fixed projection, no learning for edge efficiency)
        state_emb = cls_out / (np.linalg.norm(cls_out) + 1e-6)
        policy_sims = (self.policy_proj @ state_emb)  # [10, 64] @ [64] = [10]

        # Compute inference metrics for research
        latency_ms = (time.time() - start_time) * 1000 if start_time else 0
        memory_estimate = self._estimate_memory_usage(tokens.shape, early_exit_info is not None)

        urgency_names = ["low", "medium", "high"]
        urgency_name = urgency_names[int(urgency_probs.argmax())]

        return {
            # Predictions
            "action_probs": action_probs,
            "urgency_probs": urgency_probs,
            "intent_probs": intent_probs,
            "policy_sims": policy_sims,
            "cls_embedding": cls_out.copy(),

            # Named predictions (needed by inference smoothing & display)
            "urgency_name": urgency_name,
            "fallback_applied": False,

            # Research metadata
            "early_exit": early_exit_info,
            "latency_ms": latency_ms,
            "layers_executed": len(layers_to_run) if early_exit_info is None else \
                            self.layers.index([l for l in self.layers if l.early_exit == early_exit_info[0]][0]) + 1 if any(l.early_exit for l in self.layers) else len(layers_to_run),
            "latency_ms": latency_ms,
            "memory_mb": memory_estimate,
            "quantized": use_quantized and cfg.quantize_weights,
            "sparse_attention": cfg.sparse_attention
        }

    def _estimate_memory_usage(self, token_shape: Tuple[int, int], early_exited: bool) -> float:
        """Estimate peak memory usage in MB (research metric)"""
        # Approximate: activations + weights + intermediates
        d = self.cfg.d_model
        seq = token_shape[0]

        # Activations: [seq, d] * 4 bytes (float32) * 3 copies (Q,K,V)
        activation_mb = (seq * d * 4 * 3) / (1024**2)

        # Weights: ~n_layers * (4*d² + 2*d*ff) * 4 bytes
        weight_mb = (self.cfg.n_layers * (4*d*d + 2*d*self.cfg.d_ff) * 4) / (1024**2)

        # Reduce if early exited or quantized
        if early_exited:
            activation_mb *= 0.6  # Fewer layers = less memory
        if self.cfg.quantize_weights:
            weight_mb *= 0.25  # int8 vs float32

        return round(activation_mb + weight_mb + 2.0, 2)  # +2MB for overhead

    def save_for_edge(self, path: str, format: str = "numpy"):
        """
        Export model for edge deployment
        Formats: "numpy" (research), "onnx" (deployment), "tflite" (mobile)
        """
        if format == "numpy":
            # Simple numpy save (research prototyping)
            state = {
                "config": self.cfg.__dict__,
                "patch_proj": self.patch_proj,
                "pos_enc": self.pos_enc,
                "cls_token": self.cls_token,
                "head_action": self.head_action,
                "head_urgency": self.head_urgency,
                "head_intent": self.head_intent,
                "policy_proj": self.policy_proj,
            }
            # Add layer weights
            for i, layer in enumerate(self.layers):
                state[f"layer{i}_Wq"] = layer.Wq
                state[f"layer{i}_Wk"] = layer.Wk
                state[f"layer{i}_Wv"] = layer.Wv
                state[f"layer{i}_Wo"] = layer.Wo
                state[f"layer{i}_W1"] = layer.W1
                state[f"layer{i}_W2"] = layer.W2
                state[f"layer{i}_b1"] = layer.b1
                state[f"layer{i}_b2"] = layer.b2
                state[f"layer{i}_g1"] = layer.g1
                state[f"layer{i}_g2"] = layer.g2
                state[f"layer{i}_b_ln1"] = layer.b_ln1
                state[f"layer{i}_b_ln2"] = layer.b_ln2

            np.savez_compressed(path, **state)
            print(f"[EXPORT] Model saved to {path} (numpy format)")

        elif format == "onnx":
            # Research note: ONNX export requires PyTorch conversion
            # This is a placeholder for the conversion pipeline
            print("[EXPORT] ONNX export requires PyTorch model conversion")
            print("  Use train.py to export PyTorch model, then convert with onnxruntime")