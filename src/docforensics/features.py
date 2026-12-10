"""Extratores forenses: RGB normalizado, Error Level Analysis (ELA) e resíduos SRM.

ELA: Krawetz, N. "A Picture's Worth: Digital Image Analysis and Forensics", Black Hat, 2007.
SRM: Fridrich & Kodovský, "Rich Models for Steganalysis of Digital Images", IEEE TIFS, 2012;
     os três filtros usados aqui seguem Zhou et al., "Learning Rich Features for Image
     Manipulation Detection" (RGB-N), CVPR 2018.
"""
from __future__ import annotations

import cv2
import numpy as np

from .synth.render import jpeg

CHANNELS = {"rgb": 3, "ela": 3, "srm": 3}
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

_SRM = [
    np.array([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
             np.float32) / 4,
    np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2],
              [-1, 2, -2, 2, -1]], np.float32) / 12,
    np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
             np.float32) / 2,
]


def ela(img: np.ndarray, quality: int = 90, scale: float = 15.0) -> np.ndarray:
    """|I - JPEG_q(I)| com escala FIXA (não normalizada por imagem), em [0, 1]. HxWx3."""
    diff = np.abs(img.astype(np.float32) - jpeg(img, quality).astype(np.float32)) / 255.0
    return np.clip(diff * scale, 0, 1)


def srm(img: np.ndarray, trunc: float = 3.0) -> np.ndarray:
    """Três resíduos de alta frequência sobre a luminância, truncados em [-T, T] -> [-1, 1]. HxWx3."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    res = [cv2.filter2D(gray, -1, k, borderType=cv2.BORDER_REFLECT) for k in _SRM]
    return np.clip(np.stack(res, -1), -trunc, trunc) / trunc


def build_input(img: np.ndarray, inputs, ela_quality: int = 90) -> np.ndarray:
    """Empilha os canais pedidos. Retorna float32 CxHxW."""
    chans = []
    for name in inputs:
        if name == "rgb":
            chans.append((img.astype(np.float32) / 255.0 - _MEAN) / _STD)
        elif name == "ela":
            chans.append(ela(img, ela_quality) * 2 - 1)
        elif name == "srm":
            chans.append(srm(img))
        else:
            raise ValueError(name)
    return np.ascontiguousarray(np.concatenate(chans, -1).transpose(2, 0, 1))


def n_channels(inputs) -> int:
    return sum(CHANNELS[i] for i in inputs)
