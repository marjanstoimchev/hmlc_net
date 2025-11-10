"""
HMLC model implementation following the paper's architecture:
Encoder -> Average Pooling -> Single FC head over all nodes (leaf + intermediate)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class HMLCNet(nn.Module):
    """
    Minimal end-to-end HMLC model (encoder -> AvgPool -> FC over all nodes).
    - Works with CNN backbones (feature map output) and ViT-style backbones
      (token embeddings) as long as they expose either:
        * forward_features(x)
        * or regular forward(x) returning a feature map / token tensor.
    """
    def __init__(
        self,
        encoder: nn.Module,
        num_classes: int,
        feat_dim: Optional[int] = None,
        use_encoder_forward_features: Optional[bool] = None,
    ):
        """
        Args:
            encoder: backbone with parameters θ (E_θ).
            num_classes: total classes (leaf + intermediate).
            feat_dim: feature dimension d **after pooling**.
                      If None, we'll infer at first forward pass (lazy init).
            use_encoder_forward_features: force using encoder.forward_features(x).
        """
        super().__init__()
        self.encoder = encoder
        self.num_classes = num_classes
        self._lazy = feat_dim is None

        # Heuristics for feature extraction method
        if use_encoder_forward_features is None:
            use_encoder_forward_features = hasattr(encoder, "forward_features")
        self._use_forward_features = use_encoder_forward_features

        # Pool to a single feature vector f ∈ R^d (as in the paper)
        self.avgpool2d = nn.AdaptiveAvgPool2d(1)

        # Head (initialized lazily if feat_dim not provided)
        self.fc = None if self._lazy else nn.Linear(feat_dim, num_classes)

    @torch.no_grad()
    def _infer_and_build_head(self, x: torch.Tensor):
        f = self._encode(x)
        d = f.shape[-1]
        self.fc = nn.Linear(d, self.num_classes).to(f.device)
        # Kaiming/normal is fine; PyTorch default is already good

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns pooled feature vectors f of shape [B, d].
        Handles:
          - CNN: 4D feature map -> AvgPool2d -> [B, d]
          - ViT: 3D token tensor [B, T, d] or [B, d] from forward_features
        """
        enc = self.encoder.forward_features(x) if self._use_forward_features else self.encoder(x)

        # If tuple/dict, pick the most likely feature tensor
        if isinstance(enc, (tuple, list)):
            # pick last tensor-like item
            enc = next(t for t in reversed(enc) if torch.is_tensor(t))
        elif isinstance(enc, dict):
            # common keys in timm: "x", "features", "last_hidden_state"
            for k in ("x", "features", "last_hidden_state"):
                if k in enc and torch.is_tensor(enc[k]):
                    enc = enc[k]
                    break

        if enc.dim() == 4:
            # CNN feature map: [B, C, H, W] -> [B, C]
            enc = self.avgpool2d(enc).flatten(1)
        elif enc.dim() == 3:
            # ViT tokens: [B, T, d] — paper uses average pooling before FC
            # (if there is a CLS token and you prefer it, swap to enc[:,0])
            enc = enc.mean(dim=1)
        elif enc.dim() == 2:
            # Already [B, d]
            pass
        else:
            raise RuntimeError(f"Unsupported encoder output shape: {enc.shape}")
        return enc

    def forward(self, x: torch.Tensor, return_probs: bool = True):
        """
        Returns:
            logits: [B, C]
            probs:  [B, C] if return_probs else None
        """
        if self.fc is None:
            self._infer_and_build_head(x)

        f = self._encode(x)               # f ∈ R^{B×d}
        logits = self.fc(f)               # z ∈ R^{B×C}
        probs = torch.sigmoid(logits) if return_probs else None
        return {"logits": logits, "probs": probs, "feat": f}
