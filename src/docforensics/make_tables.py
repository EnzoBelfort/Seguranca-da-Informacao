"""Gera tabelas (md/tex/csv) e figuras do artigo a partir de runs/*/eval.

python -m docforensics.make_tables --runs runs --out results
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from .metrics import bootstrap_ci  # noqa: E402

RUN_LABELS = {"e1_rgb": "RGB", "e1_ela": "ELA", "e1_srm": "SRM", "e1_rgb_ela": "RGB+ELA",
              "e1_rgb_srm": "RGB+SRM", "e1_rgb_ela_srm": "RGB+ELA+SRM",
              "e4_shortcut_rgb_ela": "RGB+ELA (treino enviesado)",
              "v2_rgb": "RGB (v2)", "v2_ela": "ELA (v2)", "v2_rgb_ela": "RGB+ELA (v2)",
              "v2_srm": "SRM (v2)", "v2_rgb_ela_srm": "RGB+ELA+SRM (v2)"}
COND_LABELS = {"mixed": "Misto", "png": "PNG", "jpeg95": "JPEG95", "jpeg85": "JPEG85",
               "jpeg70": "JPEG70", "jpeg50": "JPEG50", "double_jpeg": "JPEG90→70",
               "resize075": "Redim. 0,75", "print_scan": "Impr./digit."}
TT_LABELS = {"copy_move": "Copy-move", "splicing": "Splicing", "text_edit": "Edição de texto"}


def fmt(v, d=3):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def write_table(df: pd.DataFrame, name: str, out: Path, caption: str):
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    cols = list(df.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    (out / f"{name}.md").write_text(f"**{caption}**\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$").replace("→", r"$\to$")  # noqa: E731
    tex = [r"\begin{table}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}",
           r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{l" + "c" * (len(cols) - 1) + "}",
           r"\hline", " & ".join(esc(c) for c in cols) + r" \\", r"\hline"]
    tex += [" & ".join(esc(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    tex += [r"\hline", r"\end{tabular}}", r"\end{table}"]
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def ci_f1(pi: pd.DataFrame):
    v = pi.loc[pi.label == 1, "f1"].values
    return bootstrap_ci(lambda i: float(v[i].mean()), len(v))


def ci_auc(pi: pd.DataFrame):
    y, s = pi.label.values, pi.score.values

    def f(i):
        return float(roc_auc_score(y[i], s[i])) if len(np.unique(y[i])) == 2 else float("nan")
    return bootstrap_ci(f, len(y), B=500)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    tdir, fdir = out / "tables", out / "figures"
    fdir.mkdir(parents=True, exist_ok=True)

    sums, pis = [], []
    for d in sorted(runs.glob("*/eval/summary.csv")):
        sums.append(pd.read_csv(d))
        pis.append(pd.read_csv(d.parent / "per_image.csv"))
    if not sums:
        print("nenhum resultado em", runs)
        return
    S = pd.concat(sums, ignore_index=True)
    PI = pd.concat(pis, ignore_index=True)
    order = [r for r in RUN_LABELS if r in set(S.run)] + sorted(set(S.run) - set(RUN_LABELS))
    e1_runs = [r for r in order if r.startswith("e1_")]
    lab = lambda r: RUN_LABELS.get(r, r)  # noqa: E731

    # ---- E1: comparação de entradas (teste, condição mista)
    rows = []
    for r in e1_runs:
        s = S[(S.run == r) & (S.split == "test") & (S.condition == "mixed")].iloc[0]
        pi = PI[(PI.run == r) & (PI.split == "test") & (PI.condition == "mixed")]
        lo, hi = ci_f1(pi)
        alo, ahi = ci_auc(pi)
        rows.append({"Entrada": lab(r),
                     "F1 pixel": f"{s.f1_mean_tampered:.3f} [{lo:.3f}, {hi:.3f}]",
                     "IoU pixel": fmt(s.iou_mean_tampered), "AUC pixel": fmt(s.pixel_auc),
                     "AUC imagem": f"{s.img_auc:.3f} [{alo:.3f}, {ahi:.3f}]",
                     "F1 imagem": fmt(s.img_f1), "Acc. imagem": fmt(s.img_acc),
                     "FP px autênt. (%)": fmt(100 * s.fp_rate_authentic, 2)})
    if rows:
        write_table(pd.DataFrame(rows), "e1_entradas", tdir,
                    "E1 — Comparação de entradas no teste (condição mista). F1/IoU médios nas imagens "
                    "adulteradas; IC 95\\% por bootstrap entre colchetes.")

    # ---- E2: robustez
    T = S[(S.split == "test") & S.run.isin(e1_runs)]
    conds = [c for c in COND_LABELS if c in set(T.condition)]
    for metric, nm, cap in (("f1_mean_tampered", "e2_robustez_f1", "F1 de pixel"),
                            ("img_auc", "e2_robustez_auc", "AUC de imagem")):
        if T.empty:
            break
        pv = T.pivot(index="run", columns="condition", values=metric).reindex(e1_runs)[conds]
        tab = pv.map(fmt).rename(columns=COND_LABELS).reset_index().rename(columns={"run": "Entrada"})
        tab["Entrada"] = tab["Entrada"].map(lab)
        write_table(tab, nm, tdir, f"E2 — {cap} sob pós-processamentos (teste).")
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for r in e1_runs:
            ax.plot([COND_LABELS[c] for c in conds], pv.loc[r].values, marker="o", label=lab(r))
        ax.set_ylabel(cap)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=3)
        plt.xticks(rotation=25)
        fig.tight_layout()
        fig.savefig(fdir / f"{nm}.png", dpi=150)
        plt.close(fig)

    # ---- E3: generalização para layout inédito
    rows = []
    for r in e1_runs:
        for c in ("mixed", "jpeg85"):
            a_ = S[(S.run == r) & (S.split == "test") & (S.condition == c)]
            b_ = S[(S.run == r) & (S.split == "test_unseen") & (S.condition == c)]
            if a_.empty or b_.empty:
                continue
            a_, b_ = a_.iloc[0], b_.iloc[0]
            rows.append({"Entrada": lab(r), "Condição": COND_LABELS[c],
                         "F1 px (layouts vistos)": fmt(a_.f1_mean_tampered),
                         "F1 px (layout inédito)": fmt(b_.f1_mean_tampered),
                         "AUC img (vistos)": fmt(a_.img_auc), "AUC img (inédito)": fmt(b_.img_auc)})
    if rows:
        write_table(pd.DataFrame(rows), "e3_generalizacao", tdir,
                    "E3 — Generalização para um layout de documento nunca visto no treino.")

    # ---- E4: atalho de formato
    e4 = [r for r in order if r.startswith("e4_")]
    if e4 and "e1_rgb_ela" in set(S.run):
        rows = []
        for r in ["e1_rgb_ela"] + e4:
            for c in ("png", "jpeg85", "mixed"):
                s = S[(S.run == r) & (S.split == "test") & (S.condition == c)]
                if s.empty:
                    continue
                s = s.iloc[0]
                rows.append({"Modelo": lab(r), "Condição de teste": COND_LABELS[c],
                             "% previstas adulteradas": fmt(100 * (s.img_tp + s.img_fp) / s.n, 1),
                             "Acc. imagem": fmt(s.img_acc), "AUC imagem": fmt(s.img_auc),
                             "F1 pixel": fmt(s.f1_mean_tampered)})
        write_table(pd.DataFrame(rows), "e4_atalho", tdir,
                    "E4 — Efeito de um treino com viés de formato (autênticos em PNG, adulterados em JPEG). "
                    "Metade do teste é adulterada.")

    # ---- E5: por tipo de fraude e tamanho da região
    M = PI[(PI.split == "test") & (PI.condition == "mixed") & PI.run.isin(e1_runs) & (PI.label == 1)].copy()
    if not M.empty:
        thr_img = S.set_index("run")["thr_img"].groupby(level=0).first()
        M["detectada"] = M.score >= M.run.map(thr_img)
        pv = M.pivot_table(index="run", columns="tamper_type", values="f1", aggfunc="mean").reindex(e1_runs)
        det = M.pivot_table(index="run", columns="tamper_type", values="detectada", aggfunc="mean").reindex(e1_runs)
        tab = pd.DataFrame({"Entrada": [lab(r) for r in pv.index]})
        for t in pv.columns:
            tab[f"F1 px {TT_LABELS.get(t, t)}"] = pv[t].map(fmt).values
            tab[f"Detecção {TT_LABELS.get(t, t)}"] = det[t].map(lambda v: fmt(100 * v, 1)).values
        write_table(tab, "e5_tipo_fraude", tdir,
                    "E5 — F1 de pixel e taxa de detecção (\\%) por tipo de adulteração (teste, misto).")
        M["area_bin"] = pd.qcut(M.mask_area, 3, labels=["pequena", "média", "grande"])
        pa = M.pivot_table(index="run", columns="area_bin", values="f1", aggfunc="mean",
                           observed=False).reindex(e1_runs)
        q = M.mask_area.quantile([1 / 3, 2 / 3]).values
        tab = pa.map(fmt).reset_index().rename(columns={"run": "Entrada"})
        tab["Entrada"] = tab["Entrada"].map(lab)
        write_table(tab, "e5_tamanho_regiao", tdir,
                    f"E5 — F1 de pixel por tamanho da região adulterada (tercis: <{q[0]:.0f}, "
                    f"{q[0]:.0f}–{q[1]:.0f}, >{q[1]:.0f} px).")
        fig, ax = plt.subplots(figsize=(7, 3.4))
        pv.rename(index=lab, columns=TT_LABELS).plot.bar(ax=ax)
        ax.set_ylabel("F1 de pixel")
        ax.set_ylim(0, 1)
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=20)
        fig.tight_layout()
        fig.savefig(fdir / "e5_tipo_fraude.png", dpi=150)
        plt.close(fig)

    # ---- v1 x v2: Dice de lote x Dice por imagem (mesma entrada, única mudança)
    rows = []
    for inp in ("rgb", "ela", "srm", "rgb_ela", "rgb_ela_srm"):
        for ver, r in (("v1 (Dice de lote)", f"e1_{inp}"), ("v2 (Dice por imagem)", f"v2_{inp}")):
            if r not in set(S.run):
                continue
            g = lambda c, m: S[(S.run == r) & (S.split == "test") & (S.condition == c)][m].iloc[0]  # noqa: E731
            pi = PI[(PI.run == r) & (PI.split == "test") & (PI.condition == "mixed") & (PI.label == 1)]
            by_t = pi.groupby("tamper_type").f1.mean()
            pf = runs / r / "eval" / "photo_fp.json"
            share = json.loads(pf.read_text())["fp_share_photo"] if pf.exists() else float("nan")
            rows.append({"Entrada": RUN_LABELS.get(f"e1_{inp}", inp), "Perda": ver,
                         "F1 px misto": fmt(g("mixed", "f1_mean_tampered")),
                         "F1 px PNG": fmt(g("png", "f1_mean_tampered")),
                         "F1 px JPEG85": fmt(g("jpeg85", "f1_mean_tampered")),
                         "F1 copy-move": fmt(by_t.get("copy_move")),
                         "F1 splicing": fmt(by_t.get("splicing")),
                         "F1 edição": fmt(by_t.get("text_edit")),
                         "AUC img misto": fmt(g("mixed", "img_auc")),
                         "FP na foto (%)": fmt(100 * share, 1)})
    if any(r["Perda"].startswith("v2") for r in rows):
        write_table(pd.DataFrame(rows), "v2_comparacao", tdir,
                    "Dice de lote (v1) x Dice por imagem (v2). F1 por tipo no teste misto; "
                    "FP na foto = fração dos falsos positivos em documentos autênticos (PNG) que cai "
                    "na região da foto, que ocupa cerca de 12\\% da imagem.")

    # ---- melhor modelo: matriz de confusão, curvas de treino, exemplos
    if e1_runs:
        E = S[(S.split == "test") & (S.condition == "mixed") & S.run.isin(e1_runs)]
        best = E.sort_values("f1_mean_tampered").iloc[-1]
        cm = np.array([[best.img_tn, best.img_fp], [best.img_fn, best.img_tp]])
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=12)
        ax.set_xticks([0, 1], ["Autêntico", "Adulterado"])
        ax.set_yticks([0, 1], ["Autêntico", "Adulterado"])
        ax.set_xlabel("Predito")
        ax.set_ylabel("Real")
        ax.set_title(lab(best.run))
        fig.tight_layout()
        fig.savefig(fdir / "matriz_confusao_melhor.png", dpi=150)
        plt.close(fig)
        ex = runs / best.run / "eval" / "examples"
        if ex.exists():
            shutil.copytree(ex, fdir / "exemplos", dirs_exist_ok=True)
        print("melhor modelo (F1 px, teste misto):", best.run, f"{best.f1_mean_tampered:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for r in order:
        h = runs / r / "history.csv"
        if not h.exists():
            continue
        df = pd.read_csv(h)
        ax[0].plot(df.epoch, df.loss, label=lab(r))
        v = df.dropna(subset=["f1_best"])
        ax[1].plot(v.epoch, v.f1_best, marker=".", label=lab(r))
    ax[0].set_title("Perda de treino")
    ax[1].set_title("F1 de pixel (validação)")
    for x in ax:
        x.set_xlabel("época")
        x.grid(alpha=0.3)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fdir / "curvas_treino.png", dpi=150)
    plt.close(fig)

    S.to_csv(tdir / "todos_resultados.csv", index=False)
    print("tabelas em", tdir, "| figuras em", fdir)


if __name__ == "__main__":
    main()
