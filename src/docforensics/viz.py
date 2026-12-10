"""Visualizações: sobreposição da máscara prevista e painéis para o artigo."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def overlay(img: np.ndarray, pred: np.ndarray, color=(255, 0, 0), alpha=0.45) -> np.ndarray:
    out = img.astype(np.float32).copy()
    m = pred.astype(bool)
    out[m] = out[m] * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.clip(0, 255).astype(np.uint8)


def save_panel(img, mask, prob, thr, path, title=""):
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    ax[0].imshow(img)
    ax[0].set_title("Entrada")
    ax[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    ax[1].set_title("Máscara real")
    ax[2].imshow(prob, cmap="magma", vmin=0, vmax=1)
    ax[2].set_title("Probabilidade")
    ax[3].imshow(overlay(img, prob >= thr))
    ax[3].set_title(f"Predição (limiar {thr:.2f})")
    for a in ax:
        a.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
