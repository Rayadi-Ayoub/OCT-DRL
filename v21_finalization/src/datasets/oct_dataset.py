"""PyTorch dataset for processed OCT volume npz files.

PROVENANCE: byte-identical copy of the frozen V2 repo file
``workspace/workspace/oct-drl/src/datasets/oct_dataset.py`` (frozen @
c752731), copied into ``v21_research`` per the sealed Phase 0/1 protocol
(reports/V21_PHASE01_PROTOCOL.md). Reads the frozen repo's
``data/processed/*.npz`` READ-ONLY.

Yields (imgs, mask, burden, label, name):
  imgs   uint8 (N, 224, 224) -> float normalized in [0,1]
  mask   uint8 (N, M, M)
  burden float (N,)
"""

# COPIED from v21_research/src/datasets/oct_dataset.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class OCTVolumeDataset(Dataset):
    def __init__(self, data_dir: str | Path, split_csv: str | Path,
                 labeled_only: bool = False, max_slices: int | None = None):
        self.data_dir = Path(data_dir)
        df = pd.read_csv(split_csv)
        if labeled_only:
            df = df[df.labeled]
        self.df = df.reset_index(drop=True)
        self.classes = ["AMD", "DME"]
        self.max_slices = max_slices  # uniform subsample (CPU-friendly)

    def __len__(self) -> int:
        return len(self.df)

    def _subsample(self, arr):
        if self.max_slices is None or arr.shape[0] <= self.max_slices:
            return arr
        idx = np.linspace(0, arr.shape[0] - 1, self.max_slices).astype(int)
        return arr[idx]

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        z = np.load(self.data_dir / f"{row['name']}.npz")
        imgs = torch.from_numpy(self._subsample(z["imgs"])).float().div_(255.0).unsqueeze(1)
        mask = torch.from_numpy(self._subsample(z["mask"]))
        burden = torch.from_numpy(self._subsample(z["lesion_burden"]))
        label = self.classes.index(z["disease"].item() if hasattr(z["disease"], "item") else str(z["disease"]))
        return {
            "imgs": imgs, "mask": mask, "burden": burden,
            "label": label, "name": str(z["name"]),
        }
