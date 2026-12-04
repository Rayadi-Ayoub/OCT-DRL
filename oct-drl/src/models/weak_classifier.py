"""Deliberately weak volume classifier: PCA + logistic regression probe.

Used for the "force information aggregation" ablation: single-slice
evidence is weak (near chance), accuracy grows as more slices are pooled,
so the RL agent must visit and SELECT multiple B-scans instead of
classifying from one slice.

Interface matches VolumeClassifier: forward takes (S,512) or (1,512)
pooled-embedding input and returns logits (1,2).
"""

import torch
import torch.nn as nn


class WeakVolumeClassifier(nn.Module):
    def __init__(self, in_dim: int = 512, n_comp: int = 16, num_classes: int = 2):
        super().__init__()
        self.register_buffer("mean_", torch.zeros(in_dim))
        self.register_buffer("comp", torch.zeros(n_comp, in_dim))   # PCA components
        self.register_buffer("w", torch.zeros(n_comp, num_classes))
        self.register_buffer("b", torch.zeros(num_classes))

    @property
    def n_comp(self) -> int:
        return int(self.comp.shape[0])

    def project(self, z: torch.Tensor) -> torch.Tensor:
        """(S,512) -> (S,n_comp) per-slice projections (used for slice AUC)."""
        return (z - self.mean_) @ self.comp.T

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (S,512) or (1,512) -> logits (1,2) over the pooled embedding."""
        pooled = z.mean(dim=0)                        # (512,)
        x = (pooled - self.mean_) @ self.comp.T       # (n_comp,)
        return (x @ self.w + self.b).unsqueeze(0)     # (1,2)
