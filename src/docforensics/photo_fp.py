"""Atalho semântico da foto: quanto dos falsos positivos em documentos AUTÊNTICOS cai na foto.

python -m docforensics.photo_fp --runs runs
Grava runs/<exp>/eval/photo_fp.json. Usa o teste em PNG e o limiar de pixel da validação.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import SynthDocs
from .evaluate import load_run
from .model import predict, use_amp
from .synth.render import LAYOUTS

PAD = 8  # cobre o deslocamento aleatório do layout (±4 px)


@torch.no_grad()
def analyse(run: Path, device, condition="png"):
    cfg, model = load_run(run, device)
    amp = use_amp(device, cfg.get("amp", "auto"))
    thr = json.loads((run / "eval" / "thresholds.json").read_text())["pixel"]
    ds = SynthDocs(cfg["data_root"], "test", cfg["inputs"], condition=condition, seed=cfg["seed"],
                   ela_quality=cfg["ela_quality"])
    idx = ds.meta.index[ds.meta.label == 0]
    fp_in = fp_all = 0
    cover, box_area = [], []
    for i in idx:
        pred = predict(model, ds[i]["x"][None].to(device), amp).cpu().numpy()[0, 0] >= thr
        x, y, w, h = LAYOUTS[int(ds.meta.layout[i])].photo
        box = np.zeros_like(pred)
        box[max(0, y - PAD):y + h + PAD, max(0, x - PAD):x + w + PAD] = True
        fp_in += int((pred & box).sum())
        fp_all += int(pred.sum())
        cover.append((pred & box).sum() / box.sum())
        box_area.append(box.mean())
    res = {"run": cfg["name"], "condition": condition, "n_authentic": len(idx), "thr_px": thr,
           "fp_share_photo": fp_in / fp_all if fp_all else 0.0,
           "photo_area_share": float(np.mean(box_area)),
           "photo_cover_mean": float(np.mean(cover)),
           "imgs_photo_cover_gt10": float(np.mean(np.array(cover) > 0.1)),
           "fp_px_mean": fp_all / len(idx)}
    (run / "eval" / "photo_fp.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run in sorted(Path(a.runs).iterdir()):
        if not (run / "eval" / "thresholds.json").exists() or not (run / "best.pt").exists():
            continue
        if (run / "eval" / "photo_fp.json").exists() and not a.force:
            continue
        r = analyse(run, device)
        print(f"{r['run']:22s} FP na foto={100 * r['fp_share_photo']:.1f}% "
              f"(foto={100 * r['photo_area_share']:.1f}% da imagem) "
              f"foto marcada={100 * r['photo_cover_mean']:.1f}% FP px/img={r['fp_px_mean']:.0f}")


if __name__ == "__main__":
    main()
