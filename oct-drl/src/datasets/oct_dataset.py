"""PyTorch dataset for processed OCT volume npz files.

Yields (imgs, mask, burden, label, name):
  imgs   uint8 (512, 224, 224) -> float normalized in [0,1]
  mask   uint8 (512, M, M)
  burden float (512,)
"""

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
