"""Volume classifier: mean-pool B-scan embeddings -> MLP -> AMD/DME.

PROVENANCE: byte-identical copy of the frozen V2 repo file
``workspace/workspace/oct-drl/src/models/classifier.py`` (frozen @ c752731),
copied into ``v21_research`` per the sealed Phase 0/1 protocol
(reports/V21_PHASE01_PROTOCOL.md). Used FROZEN inside the RL environment to
produce the clinical-evidence reward and the terminal classification.
"""

# COPIED from v21_research/src/models/classifier.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import torch
import torch.nn as nn


class VolumeClassifier(nn.Module):
    def __init__(self, in_dim: int = 512, hidden: int = 128, num_classes: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    @staticmethod
    def pool(z: torch.Tensor) -> torch.Tensor:
        """z: (S,512) -> mean-pooled (512,)"""
        return z.mean(dim=0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (S,512) -> logits (2,)  (single volume)"""
        return self.head(self.pool(z))
