"""Condições de distribuição/pós-processamento aplicadas a documentos (treino e robustez)."""
from __future__ import annotations

import cv2
import numpy as np

from .synth.render import jpeg

EVAL_CONDITIONS = ["mixed", "png", "jpeg95", "jpeg85", "jpeg70", "jpeg50",
                   "double_jpeg", "resize075", "print_scan"]


def sample_train_condition(rng: np.random.Generator, distribution: str = "standard", label: int = 0) -> str:
    """Distribuição de treino. 'biased' reproduz o atalho de formato (E4):
    autênticos sempre em PNG e adulterados sempre em JPEG."""
    if distribution == "biased":
        return "png" if label == 0 else f"jpeg{int(rng.integers(70, 96))}"
    return "png" if rng.random() < 0.25 else f"jpeg{int(rng.integers(70, 96))}"


def _print_scan(img, mask, rng):
    h, w = mask.shape
    ang = rng.uniform(-1.5, 1.5)
    sc = rng.uniform(0.98, 1.02)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += rng.uniform(-4, 4, 2)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    a = out.astype(np.float32) / 255
    a = np.power(a, rng.uniform(0.85, 1.15))
    a = a * rng.uniform(0.92, 1.0) + rng.uniform(0.0, 0.05)  # perda de contraste do papel/scanner
    a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.8, 1.3))
    a += rng.normal(0, rng.uniform(0.01, 0.02), a.shape).astype(np.float32)
    out = np.clip(a * 255, 0, 255).astype(np.uint8)
    return jpeg(out, 85), m


def apply_condition(img: np.ndarray, mask: np.ndarray, cond: str, rng: np.random.Generator):
    """img RGB uint8, mask bool. Retorna (img, mask) após a condição."""
    if cond == "mixed":
        cond = sample_train_condition(rng)
    if cond == "png":
        return img, mask
    if cond.startswith("jpeg"):
        return jpeg(img, int(cond[4:])), mask
    if cond == "double_jpeg":
        return jpeg(jpeg(img, 90), 70), mask
    if cond == "resize075":
        h, w = mask.shape
        size = (int(w * 0.75), int(h * 0.75))
        out = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        return jpeg(out, 90), m
    if cond == "print_scan":
        return _print_scan(img, mask, rng)
    raise ValueError(f"condição desconhecida: {cond}")
