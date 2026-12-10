"""Inferência em uma imagem qualquer:

python -m docforensics.infer --run runs/e1_rgb_ela --image documento.jpg --out resultado.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import read_rgb
from .evaluate import load_run
from .features import build_input
from .metrics import image_score
from .model import predict, use_amp
from .viz import overlay


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    run = Path(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, model = load_run(run, device)
    thr = json.loads((run / "eval" / "thresholds.json").read_text()) \
        if (run / "eval" / "thresholds.json").exists() else {"pixel": 0.5, "image": 0.5}
    img = read_rgb(a.image)
    x = torch.from_numpy(build_input(img, cfg["inputs"], cfg["ela_quality"]))[None].to(device)
    prob = predict(model, x, use_amp(device, cfg.get("amp", "auto"))).cpu().numpy()[0, 0]
    score = image_score(prob)
    verdict = "ADULTERADO" if score >= thr["image"] else "AUTÊNTICO"
    pred = prob >= thr["pixel"]
    print(f"escore={score:.3f} limiar={thr['image']:.3f} -> {verdict}; "
          f"área marcada={100 * pred.mean():.2f}% da imagem")
    out = Path(a.out or Path(a.image).with_name(Path(a.image).stem + "_analise.png"))
    vis = np.concatenate([overlay(img, pred), (np.stack([prob] * 3, -1) * 255).astype(np.uint8)], 1)
    cv2.imwrite(str(out), vis[..., ::-1])
    cv2.imwrite(str(out.with_name(out.stem + "_mask.png")), (pred * 255).astype(np.uint8))
    print("salvo:", out)


if __name__ == "__main__":
    main()
