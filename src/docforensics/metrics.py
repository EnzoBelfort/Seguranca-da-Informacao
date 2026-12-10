"""Métricas de localização (pixel) e detecção (imagem)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

TOPK = 256  # pixels usados no escore da imagem


class PixelAccumulator:
    """Histogramas de probabilidade para pixels positivos/negativos: permite F1 em qualquer
    limiar e AUC de pixel global sem guardar os mapas."""

    def __init__(self, nbins: int = 1000):
        self.nbins = nbins
        self.pos = np.zeros(nbins, np.int64)
        self.neg = np.zeros(nbins, np.int64)

    def update(self, prob: np.ndarray, mask: np.ndarray):
        b = np.clip((prob.ravel() * self.nbins).astype(np.int64), 0, self.nbins - 1)
        m = mask.ravel().astype(bool)
        self.pos += np.bincount(b[m], minlength=self.nbins)
        self.neg += np.bincount(b[~m], minlength=self.nbins)

    def counts(self, thr: float):
        k = int(np.ceil(thr * self.nbins - 1e-9))
        tp, fp = int(self.pos[k:].sum()), int(self.neg[k:].sum())
        fn, tn = int(self.pos[:k].sum()), int(self.neg[:k].sum())
        return tp, fp, fn, tn

    def prf(self, thr: float):
        tp, fp, fn, _ = self.counts(thr)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f

    def best_threshold(self):
        grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
        f1s = [self.prf(t)[2] for t in grid]
        k = int(np.argmax(f1s))
        return float(grid[k]), float(f1s[k])

    def auc(self) -> float:
        P, N = self.pos.sum(), self.neg.sum()
        if P == 0 or N == 0:
            return float("nan")
        tpr = np.concatenate([[0], np.cumsum(self.pos[::-1]) / P])
        fpr = np.concatenate([[0], np.cumsum(self.neg[::-1]) / N])
        return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))


def image_score(prob: np.ndarray, k: int = TOPK) -> float:
    flat = prob.ravel()
    k = min(k, flat.size)
    return float(np.partition(flat, -k)[-k:].mean())


def pixel_stats(prob: np.ndarray, mask: np.ndarray, thr: float):
    pred = prob >= thr
    m = mask.astype(bool)
    tp = int((pred & m).sum())
    fp = int((pred & ~m).sum())
    fn = int((~pred & m).sum())
    tn = int(m.size - tp - fp - fn)
    return tp, fp, fn, tn


def f1_iou(tp, fp, fn):
    d = 2 * tp + fp + fn
    f1 = 2 * tp / d if d else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    return f1, iou


def best_image_threshold(labels, scores):
    """Limiar que maximiza o índice de Youden (TPR - FPR = acurácia balanceada - 0,5).
    Maximizar F1 com classes equilibradas e AUC baixa degenera em 'tudo adulterado'
    (F1 = 0,667), por isso não é usado."""
    labels, scores = np.asarray(labels).astype(bool), np.asarray(scores)
    cands = np.unique(np.round(scores, 4))
    if len(cands) > 400:
        cands = np.quantile(scores, np.linspace(0, 1, 401))
    best_t, best_j = 0.5, -np.inf
    for t in cands:
        pred = scores >= t
        j = pred[labels].mean() - pred[~labels].mean()
        if j > best_j:
            best_t, best_j = float(t), float(j)
    return best_t


def image_metrics(labels, scores, thr: float) -> dict:
    labels, scores = np.asarray(labels), np.asarray(scores)
    pred = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(labels, scores) if len(np.unique(labels)) == 2 else float("nan")
    return {"img_auc": float(auc), "img_acc": float((pred == labels).mean()),
            "img_f1": float(f1_score(labels, pred, zero_division=0)),
            "img_tn": int(tn), "img_fp": int(fp), "img_fn": int(fn), "img_tp": int(tp)}


def bootstrap_ci(values_fn, n: int, B: int = 1000, seed: int = 0, alpha: float = 0.05):
    """IC percentil: values_fn(indices) -> estatística."""
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(B):
        v = values_fn(rng.integers(0, n, n))
        if v == v:  # ignora NaN
            stats.append(v)
    if not stats:
        return float("nan"), float("nan")
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))
