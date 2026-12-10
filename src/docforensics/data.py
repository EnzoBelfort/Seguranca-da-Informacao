"""Dataset PyTorch sobre o dataset sintético (data/synth)."""
from __future__ import annotations

import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .degrade import apply_condition, sample_train_condition
from .features import build_input


def read_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img[..., ::-1].copy()


def read_mask(path) -> np.ndarray:
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 127


def worker_init(_):
    """Evita disputa de threads: cada worker do DataLoader usa 1 thread de OpenCV/PyTorch."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


class SynthDocs(Dataset):
    def __init__(self, root, split, inputs, train=False, condition="mixed", crop=384,
                 distribution="standard", seed=0, focus=0.7, limit=None, ela_quality=90,
                 return_image=False, tag=0):
        self.root = Path(root)
        self.split = split
        self.tag = tag
        meta = pd.read_csv(self.root / "meta.csv")
        meta = meta[meta.split == split].reset_index(drop=True)
        if limit:
            # amostra estratificada simples: mantém a proporção de rótulos
            meta = pd.concat([g.head(max(1, limit // 2)) for _, g in meta.groupby("label")])
            meta = meta.sort_values("id").reset_index(drop=True)
        self.meta = meta
        self.inputs = list(inputs)
        self.train = train
        self.condition = condition
        self.crop = crop
        self.distribution = distribution
        self.seed = seed
        self.focus = focus
        self.ela_quality = ela_quality
        self.return_image = return_image

    def __len__(self):
        return len(self.meta)

    def _rng(self, idx):
        if self.train:
            # torch semeia cada worker de forma diferente a cada época -> variação entre épocas,
            # reprodutível dado o seed global.
            return np.random.default_rng([int(torch.randint(0, 2**31 - 1, (1,)).item()), idx])
        return np.random.default_rng([self.seed, idx, zlib.crc32(self.condition.encode())])

    def _crop(self, img, mask, rng):
        h, w = mask.shape
        c = self.crop
        if mask.any() and rng.random() < self.focus:
            ys, xs = np.nonzero(mask)
            k = int(rng.integers(len(ys)))
            y0 = ys[k] - int(rng.integers(c // 8, c - c // 8))
            x0 = xs[k] - int(rng.integers(c // 8, c - c // 8))
        else:
            y0 = int(rng.integers(0, h - c + 1))
            x0 = int(rng.integers(0, w - c + 1))
        y0 = int(np.clip(y0, 0, h - c))
        x0 = int(np.clip(x0, 0, w - c))
        y0 -= y0 % 16  # mantém o alinhamento da grade JPEG (MCU 16x16)
        x0 -= x0 % 16
        return img[y0:y0 + c, x0:x0 + c], mask[y0:y0 + c, x0:x0 + c]

    def __getitem__(self, idx):
        r = self.meta.iloc[idx]
        rng = self._rng(idx)
        img = read_rgb(self.root / "images" / f"{r.id}.png")
        mask = read_mask(self.root / "masks" / f"{r.id}.png")
        if self.train:
            # Recorte ANTES da compressão: com origem alinhada a 16 px, os blocos JPEG do recorte
            # coincidem com os da imagem inteira (as condições de treino são só PNG/JPEG).
            img, mask = self._crop(img, mask, rng)
            cond = sample_train_condition(rng, self.distribution, int(r.label))
        else:
            cond = self.condition
        img, mask = apply_condition(img, mask, cond, rng)
        x = build_input(img, self.inputs, self.ela_quality)
        item = {"x": torch.from_numpy(x),
                "mask": torch.from_numpy(mask[None].astype(np.float32)),
                "label": torch.tensor(int(r.label)), "idx": idx, "tag": self.tag}
        if self.return_image:
            item["image"] = torch.from_numpy(img)
        return item
