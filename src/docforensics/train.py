"""Treino: python -m docforensics.train --config configs/e1_rgb.yaml"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import SynthDocs, worker_init
from .metrics import PixelAccumulator, best_image_threshold, image_metrics, image_score
from .model import build_model, predict, use_amp

DEFAULTS = dict(name=None, inputs=["rgb"], encoder="resnet34", pretrained=True, epochs=20,
                batch_size=8, crop=384, lr=3e-4, weight_decay=1e-4, workers=5, seed=0,
                distribution="standard", val_every=2, max_minutes=None, amp="auto", focus=0.7,
                train_limit=None, val_limit=None, ela_quality=90, data_root="data/synth",
                runs_dir="runs", dice_mode="batch")


def per_image_dice_loss(logits: torch.Tensor, y: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Dice calculada por imagem e promediada só sobre os recortes com pixels adulterados.
    Na Dice de lote, uma foto colada (~69 mil px) pesa ~100x mais que um dígito trocado
    (~800 px); aqui cada região adulterada pesa igual. Recortes sem adulteração ficam só
    com a BCE (a Dice não é definida para máscara vazia)."""
    p = torch.sigmoid(logits.float()).flatten(1)
    t = y.float().flatten(1)
    has_pos = t.sum(1) > 0
    if not has_pos.any():
        return logits.sum() * 0.0
    p, t = p[has_pos], t[has_pos]
    dice = (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)
    return (1 - dice).mean()


def load_config(path, overrides=None) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")) or {})
        cfg["name"] = cfg.get("name") or Path(path).stem
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return cfg


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model, loader, device, amp):
    model.eval()
    acc = PixelAccumulator()
    labels, scores = [], []
    for b in loader:
        prob = predict(model, b["x"].to(device, non_blocking=True), amp).cpu().numpy()[:, 0]
        masks = b["mask"].numpy()[:, 0] > 0.5
        for p, m, lab in zip(prob, masks, b["label"].tolist()):
            acc.update(p, m)
            labels.append(lab)
            scores.append(image_score(p))
    thr, f1_best = acc.best_threshold()
    im = image_metrics(labels, scores, best_image_threshold(labels, scores))
    return {"f1_05": acc.prf(0.5)[2], "f1_best": f1_best, "thr_best": thr,
            "pixel_auc": acc.auc(), "img_auc": im["img_auc"], "img_f1": im["img_f1"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data-root")
    p.add_argument("--epochs", type=int)
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--workers", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--train-limit", type=int)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--name")
    p.add_argument("--no-resume", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, {"data_root": a.data_root, "epochs": a.epochs,
                                 "max_minutes": a.max_minutes, "workers": a.workers,
                                 "batch_size": a.batch_size, "train_limit": a.train_limit,
                                 "val_limit": a.val_limit, "name": a.name})
    out = Path(cfg["runs_dir"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"[skip] {out} já concluído")
        return
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = use_amp(device, cfg["amp"])
    torch.backends.cudnn.benchmark = True
    print(f"device={device} amp={amp} cfg={json.dumps(cfg, ensure_ascii=False)}")

    common = dict(inputs=cfg["inputs"], ela_quality=cfg["ela_quality"], seed=cfg["seed"])
    train_ds = SynthDocs(cfg["data_root"], "train", train=True, crop=cfg["crop"],
                         distribution=cfg["distribution"], focus=cfg["focus"],
                         limit=cfg["train_limit"], **common)
    val_ds = SynthDocs(cfg["data_root"], "val", condition="mixed", limit=cfg["val_limit"], **common)
    nw = cfg["workers"]
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=nw,
                          pin_memory=True, drop_last=True, persistent_workers=nw > 0,
                          worker_init_fn=worker_init, prefetch_factor=4 if nw else None)
    val_dl = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=nw, pin_memory=True,
                        persistent_workers=nw > 0, worker_init_fn=worker_init)

    model = build_model(cfg["inputs"], cfg["encoder"], cfg["pretrained"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    bce = torch.nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode="binary", from_logits=True)

    start_epoch, best, elapsed_prev = 0, -1.0, 0.0
    if (out / "last.pt").exists() and not a.no_resume:
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, elapsed_prev = ck["epoch"] + 1, ck["best"], ck.get("elapsed", 0.0)
        print(f"[resume] época {start_epoch}, best={best:.4f}")

    hist_path = out / "history.csv"
    t0 = time.time()
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        losses = []
        te = time.time()
        for b in tqdm(train_dl, desc=f"ep {epoch}", leave=False):
            x = b["x"].to(device, non_blocking=True)
            y = b["mask"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = bce(logits, y) + (per_image_dice_loss(logits, y)
                                         if cfg["dice_mode"] == "per_image" else dice(logits, y))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "lr": opt.param_groups[0]["lr"],
               "epoch_sec": time.time() - te}
        elapsed = elapsed_prev + (time.time() - t0) / 60
        last_epoch = epoch == cfg["epochs"] - 1
        out_of_time = cfg["max_minutes"] is not None and elapsed >= cfg["max_minutes"]
        if (epoch + 1) % cfg["val_every"] == 0 or last_epoch or out_of_time:
            vm = validate(model, val_dl, device, amp)
            row.update(vm)
            if vm["f1_best"] > best:
                best = vm["f1_best"]
                torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val": vm},
                           out / "best.pt")
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        new = not hist_path.exists()
        with hist_path.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["epoch", "loss", "lr", "epoch_sec", "f1_05", "f1_best",
                                               "thr_best", "pixel_auc", "img_auc", "img_f1"])
            if new:
                w.writeheader()
            w.writerow(row)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "elapsed": elapsed},
                   out / "last.pt")
        if out_of_time:
            print(f"[tempo] limite de {cfg['max_minutes']} min atingido na época {epoch}")
            break
    (out / "DONE").write_text(f"best_val_f1={best:.4f}\n")
    print(f"fim: best val F1 = {best:.4f}")


if __name__ == "__main__":
    main()
