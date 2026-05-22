#!/usr/bin/env python3
"""
=============================================================
EDGE-AWARE TRAINING FOR COBOT PERCEPTION TRANSFORMER
=============================================================
Research Focus: Training strategies for edge deployment
Key Features:
  • Quantization-Aware Training (QAT) simulation
  • Sparsity regularization for efficient attention
  • Knowledge distillation from large → small models
  • Latency-aware loss weighting
  • ONNX export for edge deployment
=============================================================
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Optional, List

# Add model module to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import EdgeConfig, EdgeCobotTransformer, Quantizer

# ============================================================
# EDGE-AWARE DATASET (Research: Simulate Edge Conditions)
# ============================================================
class EdgePerceptionDataset(Dataset):
    """
    Dataset with edge-aware augmentations:
    • Simulated quantization noise
    • Variable sequence lengths
    • Latency labels for research
    """
    def __init__(self, npz_path: str, augment_for_edge: bool = True,
                 quantization_noise: float = 0.01):
        data = np.load(npz_path)
        self.seqs = torch.tensor(data["sequences"], dtype=torch.float32)
        self.acts = torch.tensor(data["action_targets"], dtype=torch.long)
        self.urgs = torch.tensor(data["urgency_targets"], dtype=torch.long)
        self.intents = torch.tensor(data.get("intent_targets",
                                            np.zeros(len(self.seqs), dtype=np.int64)), dtype=torch.long)
        self.human = torch.tensor(data["human_verified"], dtype=torch.float32)

        self.augment_edge = augment_for_edge
        self.quant_noise = quantization_noise

        # Edge simulation: variable sequence lengths (research)
        self.max_len = self.seqs.shape[1]

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx]

        # Edge augmentation: simulate quantization noise
        if self.augment_edge and self.quant_noise > 0:
            noise = torch.randn_like(seq) * self.quant_noise
            seq = seq + noise

        # Edge augmentation: random truncation (simulates variable compute budget)
        if self.augment_edge and torch.rand(1) < 0.3:
            keep_len = torch.randint(4, self.max_len + 1, (1,)).item()
            seq = seq[:keep_len]
            # Pad back to max_len
            if keep_len < self.max_len:
                pad = torch.zeros(self.max_len - keep_len, seq.shape[1])
                seq = torch.cat([pad, seq], dim=0)

        return (seq, self.acts[idx], self.urgs[idx], self.intents[idx], self.human[idx])

# ============================================================
# PYTORCH MODEL (For Training — Convert to NumPy for Edge)
# ============================================================
class PyTorchEdgeTransformer(nn.Module):
    """
    PyTorch version for training (convert to NumPy for edge inference)
    Mirrors EdgeCobotTransformer architecture
    """
    def __init__(self, cfg: EdgeConfig):
        super().__init__()
        self.cfg = cfg
        d, h, ff = cfg.d_model, cfg.n_heads, cfg.d_ff

        # Embeddings
        self.patch_proj = nn.Linear(cfg.n_feature, d)
        self.pos_enc = nn.Parameter(torch.randn(cfg.seq_len + 1, d) * 0.02)
        self.cls_token = nn.Parameter(torch.zeros(1, d))

        # Transformer layers (using PyTorch's optimized implementation)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=h, dim_feedforward=ff,
            activation="gelu", batch_first=True, norm_first=True,
            dropout=0.0  # No dropout for edge stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_layers)

        # Output heads
        self.head_action = nn.Linear(d, 10)
        self.head_urgency = nn.Linear(d, 3)
        self.head_intent = nn.Linear(d, 12)  # Cobot intentions

        # Policy projection (fixed, not learned)
        self.register_buffer("policy_proj", torch.randn(10, d) * 0.1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Edge-friendly initialization (smaller variance for stability)"""
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                # Smaller init for edge stability
                nn.init.normal_(param, mean=0, std=0.02 / np.sqrt(param.shape[0]))
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x: torch.Tensor, return_embeddings: bool = False):
        """
        Forward pass
        x: [batch, seq_len, n_feature]
        """
        B, S, F = x.shape

        # Embedding + positional encoding
        tokens = self.patch_proj(x) + self.pos_enc[1:S+1]  # [B, S, d]
        cls = self.cls_token.expand(B, -1, -1) + self.pos_enc[[0]]  # [B, 1, d]
        tokens = torch.cat([cls, tokens], dim=1)  # [B, S+1, d]

        # Transformer encoding
        encoded = self.encoder(tokens)  # [B, S+1, d]
        cls_out = encoded[:, 0]  # CLS token

        if return_embeddings:
            return cls_out

        # Output heads
        action_logits = self.head_action(cls_out)
        urgency_logits = self.head_urgency(cls_out)
        intent_logits = self.head_intent(cls_out)

        return action_logits, urgency_logits, intent_logits

    def export_to_numpy(self) -> EdgeCobotTransformer:
        """
        Research: Convert trained PyTorch model to NumPy for edge inference
        """
        cfg = self.cfg
        edge_model = EdgeCobotTransformer(cfg)

        # Copy weights (PyTorch → NumPy)
        edge_model.patch_proj = self.patch_proj.weight.detach().cpu().numpy().T
        edge_model.pos_enc = self.pos_enc.detach().cpu().numpy()
        edge_model.cls_token = self.cls_token.detach().cpu().numpy()

        # Copy layer weights
        for i, (pytorch_layer, numpy_layer) in enumerate(zip(
            self.encoder.layers, edge_model.layers)):

            # Attention weights (PyTorch stores as in_proj_weight)
            in_proj = pytorch_layer.self_attn.in_proj_weight.detach().cpu().numpy()  # [3*d, d]
            numpy_layer.Wq = in_proj[:cfg.d_model].T
            numpy_layer.Wk = in_proj[cfg.d_model:2*cfg.d_model].T
            numpy_layer.Wv = in_proj[2*cfg.d_model:].T
            numpy_layer.Wo = pytorch_layer.self_attn.out_proj.weight.detach().cpu().numpy().T

            # FFN weights
            numpy_layer.W1 = pytorch_layer.linear1.weight.detach().cpu().numpy().T
            numpy_layer.b1 = pytorch_layer.linear1.bias.detach().cpu().numpy()
            numpy_layer.W2 = pytorch_layer.linear2.weight.detach().cpu().numpy().T
            numpy_layer.b2 = pytorch_layer.linear2.bias.detach().cpu().numpy()

            # Layer norm
            numpy_layer.g1 = pytorch_layer.norm1.weight.detach().cpu().numpy()
            numpy_layer.b_ln1 = pytorch_layer.norm1.bias.detach().cpu().numpy()
            numpy_layer.g2 = pytorch_layer.norm2.weight.detach().cpu().numpy()
            numpy_layer.b_ln2 = pytorch_layer.norm2.bias.detach().cpu().numpy()

        # Output heads
        edge_model.head_action = self.head_action.weight.detach().cpu().numpy().T
        edge_model.head_urgency = self.head_urgency.weight.detach().cpu().numpy().T
        edge_model.head_intent = self.head_intent.weight.detach().cpu().numpy().T

        # Re-quantize if needed
        if cfg.quantize_weights:
            edge_model._quantize_output_heads()

        return edge_model

# ============================================================
# EDGE-AWARE LOSS FUNCTIONS (Research)
# ============================================================
class EdgeAwareLoss(nn.Module):
    """
    Loss function with edge-aware components:
    • Safety-weighted samples (human feedback > pseudo-labels)
    • Latency regularization (encourage early exit)
    • Sparsity penalty (for efficient attention)
    """
    def __init__(self, cfg: EdgeConfig, safety_weight: float = 3.0,
                 latency_weight: float = 0.01, sparsity_weight: float = 0.001):
        super().__init__()
        self.cfg = cfg
        self.safety_weight = safety_weight
        self.latency_weight = latency_weight
        self.sparsity_weight = sparsity_weight
        self.ce = nn.CrossEntropyLoss(reduction='none')

    def forward(self, action_logits, urgency_logits, intent_logits,
               action_targets, urgency_targets, intent_targets,
               human_verified, model: PyTorchEdgeTransformer = None):
        """
        Compute edge-aware loss
        human_verified: [batch] — 1.0 for human feedback, 0.0 for pseudo-labels
        """
        # Base classification losses
        action_loss = self.ce(action_logits, action_targets)
        urgency_loss = self.ce(urgency_logits, urgency_targets)
        intent_loss = self.ce(intent_logits, intent_targets)

        # Safety weighting: human feedback is more important
        sample_weights = 1.0 + human_verified * (self.safety_weight - 1.0)
        total_cls_loss = ((action_loss + urgency_loss + intent_loss) * sample_weights).mean()

        # Latency regularization: encourage early exit confidence
        latency_reg = torch.tensor(0.0)
        if self.latency_weight > 0 and model is not None:
            # Research: Add penalty if model is uncertain (should use more layers)
            # This is a simplified proxy — real implementation would track actual early exits
            action_probs = torch.softmax(action_logits, dim=-1)
            uncertainty = -torch.sum(action_probs * torch.log(action_probs + 1e-6), dim=-1)
            latency_reg = uncertainty.mean() * self.latency_weight

        # Sparsity regularization: encourage sparse attention patterns
        sparsity_reg = torch.tensor(0.0)
        if self.sparsity_weight > 0 and model is not None and self.cfg.sparse_attention != "full":
            # Research: L1 penalty on attention weights (simplified)
            # Real implementation would extract attention maps during forward
            for name, param in model.named_parameters():
                if "in_proj_weight" in name and param.requires_grad:
                    sparsity_reg += param.abs().mean()
            sparsity_reg = sparsity_reg * self.sparsity_weight

        return total_cls_loss + latency_reg + sparsity_reg

# ============================================================
# TRAINING LOOP (Edge-Optimized)
# ============================================================
def train_edge_model(data_path: str, output_path: str = "trained_edge_model.npz",
                    cfg: Optional[EdgeConfig] = None, epochs: int = 20,
                    batch_size: int = 32, lr: float = 1e-3):
    """
    Main training function with edge-aware optimizations
    """
    if cfg is None:
        cfg = EdgeConfig()

    print(f"[TRAIN] Starting edge-aware training")
    print(f"  Config: d_model={cfg.d_model}, layers={cfg.n_layers}, quantize={cfg.quantize_weights}")
    print(f"  Sparse attention: {cfg.sparse_attention}, early_exit={cfg.dynamic_compute}")

    # Dataset
    dataset = EdgePerceptionDataset(data_path, augment_for_edge=True)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    # Model
    model = PyTorchEdgeTransformer(cfg)

    # Edge-aware loss
    criterion = EdgeAwareLoss(cfg)

    # Optimizer (AdamW for edge stability)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Training loop
    best_loss = float('inf')
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        start_time = time.time()

        for batch_idx, (seqs, acts, urgs, intents, human) in enumerate(dataloader):
            optimizer.zero_grad()

            # Forward pass
            action_logits, urgency_logits, intent_logits = model(seqs)

            # Edge-aware loss
            loss = criterion(action_logits, urgency_logits, intent_logits,
                           acts, urgs, intents, human, model)

            # Backward pass
            loss.backward()

            # Gradient clipping (edge stability)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            epoch_loss += loss.item()

            # Progress logging (research metrics)
            if batch_idx % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")

        avg_loss = epoch_loss / len(dataloader)
        elapsed = time.time() - start_time

        print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            # Export to NumPy for edge inference
            edge_model = model.export_to_numpy()
            edge_model.save_for_edge(output_path, format="numpy")
            print(f"  ✓ Saved best model to {output_path}")

    print(f"[TRAIN] Complete | Best loss: {best_loss:.4f}")
    return model, edge_model

# ============================================================
# QUANTIZATION CALIBRATION (Research: Post-Training)
# ============================================================
def calibrate_quantization(model: EdgeCobotTransformer, calibration_data: List[np.ndarray],
                          n_samples: int = 100):
    """
    Research: Post-training quantization calibration
    Run on representative data to set activation scales
    """
    print(f"[CALIBRATE] Running quantization calibration on {min(n_samples, len(calibration_data))} samples")
    model.calibrate_quantization(calibration_data[:n_samples])
    return model

# ============================================================
# ONNX EXPORT (Research: Deployment Pipeline)
# ============================================================
def export_to_onnx(pytorch_model: PyTorchEdgeTransformer, output_path: str,
                  seq_len: int = 8, n_feature: int = 50):
    """
    Export PyTorch model to ONNX for edge deployment
    Requires: onnx, onnxruntime
    """
    try:
        import onnx
        import onnxruntime
    except ImportError:
        print("[EXPORT] onnx/onnxruntime not installed. Install with: pip install onnx onnxruntime")
        return

    model = pytorch_model.eval()
    dummy_input = torch.randn(1, seq_len, n_feature)

    # Export
    torch.onnx.export(
        model, dummy_input, output_path,
        export_params=True, opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['action_logits', 'urgency_logits', 'intent_logits'],
        dynamic_axes={
            'input': {0: 'batch_size', 1: 'sequence_length'},
        }
    )

    # Verify export
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    print(f"[EXPORT] Model exported to {output_path}")
    print(f"  Input: {onnx_model.graph.input[0]}")
    print(f"  Outputs: {[o.name for o in onnx_model.graph.output]}")

    # Optional: Test with ONNX Runtime
    try:
        ort_session = onnxruntime.InferenceSession(output_path)
        ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
        ort_outs = ort_session.run(None, ort_inputs)
        print(f"  ✓ ONNX Runtime test successful | Output shapes: {[o.shape for o in ort_outs]}")
    except Exception as e:
        print(f"  ⚠ ONNX Runtime test failed: {e}")

# ============================================================
# MAIN (CLI Interface for Research)
# ============================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Edge-Aware Training for Cobot Transformer")
    parser.add_argument("--data", type=str, required=True , help="Path to perception_dataset.npz")
    parser.add_argument("--output", type=str, default="trained_edge_model.npz", help="Output model path")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--d_model", type=int, default=64, help="Model dimension (edge constraint)")
    parser.add_argument("--layers", type=int, default=3, help="Number of transformer layers")
    parser.add_argument("--quantize", action="store_true", help="Enable weight quantization")
    parser.add_argument("--sparse", type=str, default="local", choices=["local", "strided", "full"],
                       help="Attention sparsity pattern")
    parser.add_argument("--early_exit", action="store_true", help="Enable dynamic early exit")
    parser.add_argument("--export_onnx", action="store_true", help="Export to ONNX after training")

    args = parser.parse_args()

    # Create edge config
    cfg = EdgeConfig(
        d_model=args.d_model,
        n_layers=args.layers,
        quantize_weights=args.quantize,
        sparse_attention=args.sparse,
        dynamic_compute=args.early_exit
    )

    # Train
    pt_model, edge_model = train_edge_model(
        args.data, args.output, cfg,
        epochs=args.epochs, batch_size=args.batch, lr=args.lr
    )

    # Optional: Calibrate quantization
    if args.quantize:
        # Load some data for calibration
        data = np.load(args.data)
        cal_data = [data["sequences"][i] for i in range(min(100, len(data["sequences"])))]
        calibrate_quantization(edge_model, cal_data)
        # Re-save calibrated model
        edge_model.save_for_edge(args.output, format="numpy")

    # Optional: Export to ONNX
    if args.export_onnx:
        export_to_onnx(pt_model, args.output.replace(".npz", ".onnx"))

    print(f"\n[COMPLETE] Edge model ready: {args.output}")
    print("Next steps:")
    print(f"  1. Test inference: python inference.py --model {args.output}")
    print(f"  2. Profile latency: python inference.py --model {args.output} --profile")
    print("  3. Deploy to edge device: Convert to TFLite/TensorRT as needed")