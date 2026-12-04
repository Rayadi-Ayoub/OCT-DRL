"""ResNet18 B-scan encoder. Each B-scan -> 512-d embedding.

PROVENANCE: byte-identical copy of the frozen V2 repo file
``workspace/workspace/oct-drl/src/models/encoder.py`` (frozen @ c752731),
copied into ``v21_research`` per the sealed Phase 0/1 protocol
(reports/V21_PHASE01_PROTOCOL.md). Used by the fold-probe builder
(src/probes/fold_probe.py) for fold-specific probe refits and embedding
re-extraction.
"""

# COPIED from v21_research/src/models/encoder.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import torch
import torch.nn as nn
from torchvision import models


class BScanEncoder(nn.Module):
    def __init__(self, pretrained: bool = True, freeze: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        # average ImageNet RGB conv1 weights into a single OCT channel
        w = net.conv1.weight.data.clone().mean(dim=1, keepdim=True)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            net.conv1.weight.copy_(w)
        self.features = nn.Sequential(*list(net.children())[:-1])  # -> (B,512,1,1)
        self.out_dim = 512
        if freeze:
            for p in self.features.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,1,H,W) -> (B,512)"""
        return self.features(x).flatten(1)


def encode_volume(encoder: nn.Module, imgs: torch.Tensor,
                  batch_size: int = 64, device: str = "cpu",
                  grad: bool = False) -> torch.Tensor:
    """imgs: (N,1,H,W) -> embeddings (N,512), done in batches.

    grad=False: inference (no_grad). grad=True: gradients flow (training).
    """
    encoder.eval()  # ALWAYS eval mode: BN uses running stats so training
    # embeddings match inference embeddings; grads still flow to weights.
    ctx = torch.enable_grad() if grad else torch.no_grad()
    outs = []
    with ctx:
        for i in range(0, len(imgs), batch_size):
            outs.append(encoder(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs)
