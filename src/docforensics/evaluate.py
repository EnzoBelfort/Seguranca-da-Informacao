"""Avaliação: python -m docforensics.evaluate --run runs/e1_rgb

1. Escolhe o limiar de pixel e o de imagem na validação (condição 'mixed').
2. Avalia o teste em todas as condições de pós-processamento (E2) e o layout inédito (E3).
3. Grava eval/per_image.csv, eval/summary.csv, eval/thresholds.json e exemplos visuais.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from .data import SynthDocs, worker_init
from .degrade import EVAL_CONDITIONS
from .metrics import (PixelAccumulator, best_image_threshold, f1_iou, image_metrics, image_score,
                      pixel_stats)
from .model import build_model, predict, use_amp
from .viz import save_panel


def load_run(run: Path, device):
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8-sig"))
    ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model = build_model(cfg["inputs"], cfg["encoder"], pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return cfg, model


@torch.no_grad()
def run_many(model, datasets, device, amp, thr_px=None, workers=4, batch_size=2, desc=""):
    """Avalia vários datasets (split x condição) com UM único DataLoader: no Windows cada
    DataLoader novo reinicia os workers, o que custa dezenas de segundos."""
    for k, ds in enumerate(datasets):
        ds.tag = k
    # lote 1: condições diferentes têm tamanhos diferentes (ex.: resize075)
    dl = DataLoader(ConcatDataset(datasets), batch_size=1, shuffle=False, num_workers=workers,
                    pin_memory=True, prefetch_factor=4 if workers else None,
                    worker_init_fn=worker_init)
    accs = [PixelAccumulator() for _ in datasets]
    rows = [[] for _ in datasets]
    for b in tqdm(dl, desc=desc, leave=False):
        prob = predict(model, b["x"].to(device, non_blocking=True), amp).cpu().numpy()[:, 0]
        masks = b["mask"].numpy()[:, 0] > 0.5
        for p, m, idx, tag in zip(prob, masks, b["idx"].tolist(), b["tag"].tolist()):
            ds, acc = datasets[tag], accs[tag]
            acc.update(p, m)
            r = ds.meta.iloc[idx]
            row = {"id": r.id, "label": int(r.label), "tamper_type": r.tamper_type,
                   "layout": int(r.layout), "field": r.field if isinstance(r.field, str) else "",
                   "mask_area": int(m.sum()), "score": image_score(p)}
            if thr_px is not None:
                tp, fp, fn, tn = pixel_stats(p, m, thr_px)
                f1, iou = f1_iou(tp, fp, fn)
                row.update(tp=tp, fp=fp, fn=fn, tn=tn, fp_rate=fp / (fp + tn),
                           f1=f1 if r.label else np.nan, iou=iou if r.label else np.nan)
            rows[tag].append(row)
    return [(pd.DataFrame(r), a) for r, a in zip(rows, accs)]


def summarize(df: pd.DataFrame, acc: PixelAccumulator, thr_px: float, thr_img: float) -> dict:
    p, r, f = acc.prf(thr_px)
    s = {"n": len(df), "pixel_auc": acc.auc(), "pixel_p": p, "pixel_r": r, "pixel_f1_global": f,
         "pixel_f1_global_05": acc.prf(0.5)[2],
         "f1_mean_tampered": float(df.loc[df.label == 1, "f1"].mean()),
         "iou_mean_tampered": float(df.loc[df.label == 1, "iou"].mean()),
         "fp_rate_authentic": float(df.loc[df.label == 0, "fp_rate"].mean())}
    s.update(image_metrics(df.label.values, df.score.values, thr_img))
    return s


def save_examples(model, cfg, data_root, device, amp, thr, out: Path, n=8):
    ds = SynthDocs(data_root, "test", cfg["inputs"], condition="mixed", seed=cfg["seed"],
                   ela_quality=cfg["ela_quality"], return_image=True)
    out.mkdir(parents=True, exist_ok=True)
    picks = []
    for t in ("copy_move", "splicing", "text_edit"):
        picks += ds.meta.index[ds.meta.tamper_type == t][: max(1, (n - 2) // 3)].tolist()
    picks += ds.meta.index[ds.meta.label == 0][:2].tolist()
    for idx in picks:
        it = ds[idx]
        prob = predict(model, it["x"][None].to(device), amp).cpu().numpy()[0, 0]
        r = ds.meta.iloc[idx]
        save_panel(it["image"].numpy(), it["mask"].numpy()[0], prob, thr,
                   out / f"{r.id}_{r.tamper_type}.png",
                   f"{cfg['name']} | {r.id} | {r.tamper_type} | escore={image_score(prob):.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data-root")
    p.add_argument("--conditions", default=",".join(EVAL_CONDITIONS))
    p.add_argument("--unseen-conditions", default="mixed,jpeg85")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--limit", type=int, default=None, help="limita nº de imagens (debug)")
    a = p.parse_args()
    run = Path(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, model = load_run(run, device)
    amp = use_amp(device, cfg.get("amp", "auto"))
    root = a.data_root or cfg["data_root"]
    out = run / "eval"
    out.mkdir(exist_ok=True)
    mk = dict(inputs=cfg["inputs"], seed=cfg["seed"], ela_quality=cfg["ela_quality"], limit=a.limit)
    kw = dict(workers=a.workers)

    [(val_df, val_acc)] = run_many(model, [SynthDocs(root, "val", condition="mixed", **mk)],
                                   device, amp, desc="val", **kw)
    thr_px, _ = val_acc.best_threshold()
    thr_img = best_image_threshold(val_df.label.values, val_df.score.values)
    (out / "thresholds.json").write_text(json.dumps({"pixel": thr_px, "image": thr_img}, indent=2))
    print(f"limiares (validação): pixel={thr_px:.2f} imagem={thr_img:.4f}")

    jobs = [("test", c) for c in a.conditions.split(",")]
    jobs += [("test_unseen", c) for c in a.unseen_conditions.split(",") if c]
    all_rows, summaries = [], []
    results = run_many(model, [SynthDocs(root, s, condition=c, **mk) for s, c in jobs], device, amp,
                       thr_px=thr_px, desc="teste", **kw)
    for (split, cond), (df, acc) in zip(jobs, results):
        df.insert(0, "condition", cond)
        df.insert(0, "split", split)
        df.insert(0, "run", cfg["name"])
        all_rows.append(df)
        s = {"run": cfg["name"], "split": split, "condition": cond, "thr_px": thr_px,
             "thr_img": thr_img, **summarize(df, acc, thr_px, thr_img)}
        summaries.append(s)
        print(f"{split:12s} {cond:12s} F1px={s['f1_mean_tampered']:.3f} IoU={s['iou_mean_tampered']:.3f} "
              f"AUCpx={s['pixel_auc']:.3f} AUCimg={s['img_auc']:.3f} F1img={s['img_f1']:.3f}")
    pd.concat(all_rows).to_csv(out / "per_image.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    save_examples(model, cfg, root, device, amp, thr_px, out / "examples")
    print(f"salvo em {out}")


if __name__ == "__main__":
    main()
