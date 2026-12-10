"""Gera o dataset sintético: python -m docforensics.synth.generate --out data/synth"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .render import HELDOUT_LAYOUT, LAYOUTS, acquire, random_identity, render_document
from .tamper import TAMPER_FNS

TAMPERS = ("copy_move", "splicing", "text_edit")


def _split(seed: int, layout_idx: int, i: int) -> str:
    if layout_idx == HELDOUT_LAYOUT:
        return "test_unseen"
    r = np.random.default_rng([seed, layout_idx, i, 7]).random()
    return "train" if r < 0.7 else ("val" if r < 0.85 else "test")


def make_sample(args):
    layout_idx, i, seed, out_dir = args
    rng = np.random.default_rng([seed, layout_idx, i])
    layout = LAYOUTS[layout_idx]
    img, meta = render_document(layout, random_identity(rng), rng)
    img, q1 = acquire(img, rng)
    label = i % 2
    ttype = TAMPERS[(i // 2) % 3] if label else "none"
    mask = np.zeros(img.shape[:2], np.uint8)
    info = {"field": "", "old": "", "new": "", "variant": ""}
    if label:
        img, mask, info = TAMPER_FNS[ttype](img, meta, layout, rng)
    sid = f"L{layout_idx}_{i:05d}"
    out = Path(out_dir)
    cv2.imwrite(str(out / "images" / f"{sid}.png"), img[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    cv2.imwrite(str(out / "masks" / f"{sid}.png"), mask)
    ys, xs = np.nonzero(mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else (0, 0, 0, 0)
    return {"id": sid, "split": _split(seed, layout_idx, i), "layout": layout_idx,
            "layout_name": layout.name, "label": label, "tamper_type": ttype, "q1": q1,
            "mask_area": int((mask > 0).sum()), "bbox": "%d %d %d %d" % bbox, **info}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synth")
    p.add_argument("--per-layout", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    jobs = [(li, i, a.seed, str(out)) for li in range(len(LAYOUTS)) for i in range(a.per_layout)]
    rows = []
    with Pool(a.workers) as pool:
        for r in tqdm(pool.imap_unordered(make_sample, jobs, chunksize=4), total=len(jobs)):
            rows.append(r)
    df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    df.to_csv(out / "meta.csv", index=False)
    print(df.groupby(["split", "tamper_type"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
