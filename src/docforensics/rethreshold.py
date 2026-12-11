"""Recalcula o limiar de IMAGEM (na validação) e as métricas por imagem de runs já avaliados,
sem refazer a inferência no teste (os escores estão em eval/per_image.csv).

python -m docforensics.rethreshold --runs runs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from .data import SynthDocs
from .evaluate import load_run, run_many
from .metrics import best_image_threshold, image_metrics
from .model import use_amp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--only", default="", help="lista de runs separada por vírgula (padrão: todos)")
    a = p.parse_args()
    only = set(filter(None, a.only.split(",")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run in sorted(Path(a.runs).iterdir()):
        if not (run / "eval" / "summary.csv").exists() or (only and run.name not in only):
            continue
        cfg, model = load_run(run, device)
        ds = SynthDocs(cfg["data_root"], "val", cfg["inputs"], condition="mixed", seed=cfg["seed"],
                       ela_quality=cfg["ela_quality"])
        [(val_df, _)] = run_many(model, [ds], device, use_amp(device, cfg.get("amp", "auto")),
                                 workers=a.workers, desc=f"{run.name}/val")
        val_df.to_csv(run / "eval" / "val_scores.csv", index=False)
        thr_img = best_image_threshold(val_df.label.values, val_df.score.values)
        th = json.loads((run / "eval" / "thresholds.json").read_text())
        th["image"] = thr_img
        th["image_criterion"] = "youden"
        (run / "eval" / "thresholds.json").write_text(json.dumps(th, indent=2))
        S = pd.read_csv(run / "eval" / "summary.csv")
        PI = pd.read_csv(run / "eval" / "per_image.csv")
        for k, s in S.iterrows():
            x = PI[(PI.split == s.split) & (PI.condition == s.condition)]
            for m, v in image_metrics(x.label.values, x.score.values, thr_img).items():
                S.loc[k, m] = v
            S.loc[k, "thr_img"] = thr_img
        S.to_csv(run / "eval" / "summary.csv", index=False)
        t = S[(S.split == "test") & (S.condition == "mixed")].iloc[0]
        print(f"{run.name:22s} thr_img={thr_img:.4f} acc={t.img_acc:.3f} F1={t.img_f1:.3f} "
              f"TN={t.img_tn:.0f} FP={t.img_fp:.0f} FN={t.img_fn:.0f} TP={t.img_tp:.0f}")


if __name__ == "__main__":
    main()
