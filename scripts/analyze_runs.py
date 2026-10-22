"""Turn finished runs into report figures and one summary JSON.

    python scripts/analyze_runs.py --runs runs/convnext_tiny_baseline runs/tiled_mil --out report_figures

Expects in each run folder: history.csv, eval_mmrdr_val/metrics.json, eval_mmrdr_test/metrics.json.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GRADES = ["G0 none", "G1 mild", "G2 moderate", "G3 severe", "G4 PDR"]
LESIONS = ["microaneurysm", "hard_exudate", "intraretinal_hemorrhage", "vb_irma",
           "neovascularization", "vitreous_hemorrhage", "retinal_detachment"]
# Earlier Kaggle notebook results (random image-level split, different test set): context only.
NOTEBOOK = {
    "ResNet-50 (notebook)": [.8678, .5462, .5816, .7213, .7761],
    "ConvNeXt-T (notebook)": [.9164, .5154, .6276, .7213, .8657],
    "Swin-T (notebook)": [.9240, .5538, .6837, .7213, .8060],
    "Dual-res Exp 1 (notebook)": [.9954, .0615, .1735, .0, .9851],
}
COLORS = ["#1F3A5F", "#E76F51", "#2A9D8F", "#E9C46A", "#6D597A", "#8D99AE", "#43AA8B"]


def load(run):
    name = os.path.basename(os.path.normpath(run))
    out = {"name": name, "history": pd.read_csv(os.path.join(run, "history.csv"))}
    for split in ["val", "test"]:
        p = os.path.join(run, "eval_mmrdr_%s" % split, "metrics.json")
        if os.path.exists(p):
            out[split] = json.load(open(p))
    return out


def pretty(name):
    return {"convnext_tiny_baseline": "ConvNeXt-Tiny baseline (224 px)", "tiled_mil": "Tiled MIL (proposed)"}.get(name, name)


def curves(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=160)
    for i, r in enumerate(runs):
        h, c = r["history"], COLORS[i]
        axes[0].plot(h.epoch, h.train_loss, "--", color=c, label=pretty(r["name"]) + " train")
        axes[0].plot(h.epoch, h.val_loss, "-", color=c, label=pretty(r["name"]) + " val")
        axes[1].plot(h.epoch, h.val_macro_f1, "-o", ms=3, color=c, label=pretty(r["name"]))
        axes[2].plot(h.epoch, h.val_g1_recall, "-o", ms=3, color=c, label=pretty(r["name"]))
        best = h.score.idxmax()
        for ax, col in [(axes[1], "val_macro_f1"), (axes[2], "val_g1_recall")]:
            ax.plot(h.epoch[best], h[col][best], "*", ms=14, color=c)
    for ax, t in zip(axes, ["Loss (train dashed, val solid)", "Validation macro-F1", "Validation Grade 1 recall"]):
        ax.set_title(t, fontsize=11); ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=7); axes[2].legend(fontsize=8)
    fig.suptitle("Training curves (star = epoch selected on validation)", fontsize=12, color="#1F3A5F")
    fig.tight_layout(); fig.savefig(os.path.join(out, "training_curves.png")); plt.close(fig)


def confusions(runs, out, split="test"):
    rs = [r for r in runs if split in r]
    fig, axes = plt.subplots(1, len(rs), figsize=(6 * len(rs), 5), dpi=160)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, rs):
        cm = np.array(r[split]["grade"]["confusion_matrix"])
        norm = cm / cm.sum(1, keepdims=True).clip(min=1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, "%d\n%.0f%%" % (cm[i, j], 100 * norm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > .5 else "black")
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
        ax.set_xticklabels([g.split()[0] for g in GRADES]); ax.set_yticklabels([g.split()[0] for g in GRADES])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(pretty(r["name"]), fontsize=11)
    fig.suptitle("Confusion matrices on the MMRDR test set (count and row %)", fontsize=12, color="#1F3A5F")
    fig.tight_layout(); fig.savefig(os.path.join(out, "confusion_%s.png" % split)); plt.close(fig)


def per_grade(runs, out):
    series = {pretty(r["name"]): [r["test"]["grade"]["per_grade"][str(g)]["recall"] for g in range(5)]
              for r in runs if "test" in r}
    series.update(NOTEBOOK)
    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=160)
    n = len(series); w = 0.8 / n
    for k, (name, vals) in enumerate(series.items()):
        hatch = "//" if "notebook" in name else None
        ax.bar(np.arange(5) + k * w - 0.4 + w / 2, vals, w, label=name, color=COLORS[k % len(COLORS)],
               alpha=.55 if hatch else 1, hatch=hatch, edgecolor="white")
    ax.set_xticks(range(5)); ax.set_xticklabels(GRADES); ax.set_ylim(0, 1.05); ax.set_ylabel("Recall (sensitivity)")
    ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8, ncol=2)
    ax.set_title("Per-grade recall on test. Hatched = earlier notebook runs (different split, context only)",
                 fontsize=11, color="#1F3A5F")
    fig.tight_layout(); fig.savefig(os.path.join(out, "per_grade_recall.png")); plt.close(fig)


def lesion_auc(runs, out):
    rs = [r for r in runs if "test" in r and "lesion" in r["test"]]
    fig, ax = plt.subplots(figsize=(12, 4.2), dpi=160)
    w = 0.8 / max(len(rs), 1)
    for k, r in enumerate(rs):
        vals = [r["test"]["lesion"]["per_lesion"][l]["auc"] for l in LESIONS]
        ax.bar(np.arange(7) + k * w - 0.4 + w / 2, vals, w, label=pretty(r["name"]), color=COLORS[k])
    ax.set_xticks(range(7)); ax.set_xticklabels([l.replace("_", "\n") for l in LESIONS], fontsize=8)
    ax.set_ylim(0.9, 1.0); ax.set_ylabel("ROC-AUC"); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Lesion detection ROC-AUC on test", fontsize=11, color="#1F3A5F")
    fig.tight_layout(); fig.savefig(os.path.join(out, "lesion_auc.png")); plt.close(fig)


def split_dist(split_dir, out):
    fig, ax = plt.subplots(figsize=(10, 4), dpi=160)
    w = 0.27
    for k, s in enumerate(["train", "val", "test"]):
        df = pd.read_csv(os.path.join(split_dir, "mmrdr_%s.csv" % s))
        counts = df.grade.value_counts().reindex(range(5), fill_value=0)
        bars = ax.bar(np.arange(5) + (k - 1) * w, counts.values, w, label="%s (%d)" % (s, len(df)), color=COLORS[k])
        ax.bar_label(bars, fontsize=7)
    ax.set_xticks(range(5)); ax.set_xticklabels(GRADES); ax.set_ylabel("images"); ax.legend(); ax.grid(axis="y", alpha=.3)
    ax.set_title("Frozen MMRDR split: grade distribution", fontsize=11, color="#1F3A5F")
    fig.tight_layout(); fig.savefig(os.path.join(out, "split_distribution.png")); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--splits", default="splits")
    p.add_argument("--out", default="report_figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [load(r) for r in a.runs]
    curves(runs, a.out); confusions(runs, a.out, "test"); confusions(runs, a.out, "val")
    per_grade(runs, a.out); lesion_auc(runs, a.out); split_dist(a.splits, a.out)
    summary = {}
    for r in runs:
        h = r["history"]; best = int(h.score.idxmax())
        summary[r["name"]] = {"epochs_run": int(len(h)), "best_epoch": int(h.epoch[best]),
                              "minutes": float(h.minutes.sum()),
                              **{s: r[s] for s in ["val", "test"] if s in r}}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2, default=float)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
