"""Live demo: test trained models on fundus photographs that have known grades and show the accuracy.

Cloud (frozen MMRDR test split, quick random 400-photo sample with the natural grade mix):
    python -m src.demo --checkpoint runs/tiled_mil/best.pth runs/convnext_tiny_baseline/best.pth \
        --split test --random 400 --heatmaps 4 --cache-dir $HOME/cache

Full test set (2,225 images, reproduces the numbers in the report):
    python -m src.demo --checkpoint runs/tiled_mil/best.pth --split test --per-grade 0 --cache-dir $HOME/cache

Laptop fallback with the small demo pack (images + labels.csv):
    python -m src.demo --checkpoint runs/tiled_mil/best.pth --csv demo_pack/labels.csv --images demo_pack/images
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from src.config import apply_overrides
from src.data.datasets import TiledDataset, build_dataset, load_retina
from src.engine import forward, to_device
from src.metrics import grade_metrics
from src.models.factory import build_model
from src.models.heads import grade_probabilities
from src.utils import get_device

GRADE_NAMES = ["0 none", "1 mild", "2 moderate", "3 severe", "4 PDR"]
FRIENDLY = {"mil": "Tiled MIL (proposed)", "baseline_convnext_tiny": "ConvNeXt-Tiny baseline (224 px)",
            "baseline_resnet50": "ResNet-50 baseline", "baseline_swin_t": "Swin-Tiny baseline",
            "dualres": "Dual-resolution ConvNeXt"}
BAR = "=" * 72


def banner(text):
    print("\n" + BAR + "\n" + text + "\n" + BAR, flush=True)


def stratified(df, per_grade, seed, random_n=0):
    if random_n > 0:        # random sample that keeps the natural grade mix of the split
        return df.sample(min(random_n, len(df)), random_state=seed).sort_values("image_id").reset_index(drop=True)
    if per_grade <= 0:
        return df.reset_index(drop=True)
    parts = [g.sample(min(per_grade, len(g)), random_state=seed) for _, g in df.groupby("grade")]
    return pd.concat(parts).sort_values("image_id").reset_index(drop=True)


def load_images_table(args, cfg):
    """Return a table with image_id, grade, path, cache_path for the chosen photos."""
    if args.csv:
        df = pd.read_csv(args.csv)
        df["cache_path"] = [os.path.join(args.images, "%s.jpg" % i) for i in df["image_id"]]
        df["path"] = df["cache_path"]
        df["has_lesions"] = 0
        return df
    from src.data.splits import load_splits
    if args.cache_dir:
        cfg["data"]["cache_dir"] = args.cache_dir
    return load_splits(cfg)[args.split]


@torch.no_grad()
def run_model(ckpt_path, args, device, banner_no):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = apply_overrides(ck["config"], args.set)
    name = FRIENDLY.get(cfg["config_name"], cfg["config_name"])
    head = cfg["model"]["grade_head"]
    banner("STEP %d: model  %s" % (banner_no, name))
    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}).to(device).eval()
    model.load_state_dict(ck["model"])
    n_par = sum(p.numel() for p in model.parameters())
    print("checkpoint : %s (epoch %s chosen on validation data)" % (ckpt_path, ck.get("epoch")))
    print("parameters : {:,} | device: {}".format(n_par, device))
    if cfg["model"]["name"] == "tiled_mil":
        t = cfg["tiles"]
        print("input      : each photo cut into up to %d full-detail tiles of %d x %d px"
              % (t["max_tiles"], t["size"], t["size"]))
    else:
        print("input      : whole photo shrunk to %d x %d px" % (cfg["model"]["image_size"], cfg["model"]["image_size"]))

    df = stratified(load_images_table(args, cfg), args.per_grade, args.seed, args.random)
    counts = df["grade"].value_counts().sort_index().to_dict()
    print("test photos: %d  (per grade: %s)" % (len(df), counts))
    ds = build_dataset(cfg, df, train=False)
    bs = args.batch or (8 if cfg["model"]["name"] == "tiled_mil" else 32)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=args.workers)

    probs, grades = [], []
    start = time.time()
    for k, batch in enumerate(loader, 1):
        batch = to_device(batch, device)
        out = forward(model, batch)
        probs.append(grade_probabilities(out["grade_logits"], head).cpu())
        grades.append(batch["grade"].cpu())
        done = min(k * bs, len(df))
        if k % max(1, len(loader) // 10) == 0 or k == len(loader):
            print("   predicted %4d / %d photos   (%.1f photos/s)" % (done, len(df), done / (time.time() - start)), flush=True)
    secs = time.time() - start
    probs = torch.cat(probs).numpy()
    y = torch.cat(grades).numpy()
    pred = probs.argmax(1)
    gm = grade_metrics(y, pred)

    print("\nRESULT  (true grade known for every photo; %.0f s total)" % secs)
    print("  accuracy                 : %.1f%%" % (100 * gm["accuracy"]))
    print("  balanced accuracy        : %.1f%%" % (100 * gm["balanced_accuracy"]))
    print("  macro-F1                 : %.3f" % gm["macro_f1"])
    print("  agreement with graders   : QWK %.3f" % gm["qwk"])
    print("  Grade 1 (mild) found     : %.1f%%   <- the early-stage case this project targets" % (100 * gm["g1_recall"]))
    print("  Grade 1 precision        : %.1f%%" % (100 * gm["per_grade"][1]["precision"]))
    print("  referable DR (grade 2+)  : sensitivity %.1f%%, specificity %.1f%%"
          % (100 * gm["referable_sensitivity"], 100 * gm["referable_specificity"]))
    print("\n  recall per grade (share of true cases the model finds):")
    for g in range(5):
        pgm = gm["per_grade"][g]
        if pgm["support"]:
            print("    grade %-11s %5.1f%%   (%d photos)" % (GRADE_NAMES[g], 100 * pgm["recall"], pgm["support"]))
    cm = np.array(gm["confusion_matrix"])
    print("\n  confusion matrix  (rows = true grade, columns = predicted grade)")
    print("            " + "".join("pred %d  " % g for g in range(5)))
    for g in range(5):
        print("  true %d    " % g + "".join("%6d  " % v for v in cm[g]))
    print("\n  Stages 0 / 1 / 2 in detail:")
    for g in range(3):
        row = cm[g]
        if row.sum():
            print("    true grade %d (%d photos): called 0 -> %d | called 1 -> %d | called 2 -> %d | called 3+ -> %d"
                  % (g, row.sum(), row[0], row[1], row[2], row[3:].sum()))

    os.makedirs(args.out, exist_ok=True)
    tag = cfg["config_name"]
    table = pd.DataFrame({"image_id": df["image_id"], "true_grade": y, "predicted_grade": pred})
    for g in range(5):
        table["p%d" % g] = probs[:, g]
    table.to_csv(os.path.join(args.out, "predictions_%s.csv" % tag), index=False)

    if args.heatmaps and cfg["model"]["name"] == "tiled_mil":
        make_heatmaps(model, ds, df, pred, cfg, device, args, tag)
    return {"name": name, "n": len(df), "gm": gm, "secs": secs}


@torch.no_grad()
def make_heatmaps(model, ds, df, pred, cfg, device, args, tag):
    from src.xai.heatmaps import attention_map, overlay
    y = df["grade"].values
    chosen = []
    for g in [1, 0, 2, 3, 4]:          # prefer correct predictions, Grade 1 first
        idx = np.where((y == g) & (pred == g))[0]
        if len(idx):
            chosen.append(int(idx[0]))
    chosen = chosen[:args.heatmaps]
    T = 320
    sheet = Image.new("RGB", (2 * T + 10, len(chosen) * (T + 34)), "white")
    d = ImageDraw.Draw(sheet)
    for r, i in enumerate(chosen):
        heat, probs, attn = attention_map(model, ds, i, device, cfg["model"]["grade_head"])
        img = load_retina(df.iloc[i], cfg["data"]["retina_size"])
        yy = r * (T + 34)
        sheet.paste(img.resize((T, T)), (0, yy + 30))
        sheet.paste(overlay(img, heat).resize((T, T)), (T + 10, yy + 30))
        p = int(probs.argmax())
        d.text((4, yy + 4), "%s | true %s | predicted %s (%.0f%%)" % (df.iloc[i]["image_id"], GRADE_NAMES[int(y[i])],
                                                                      GRADE_NAMES[p], 100 * probs[p]), fill="black")
    path = os.path.join(args.out, "heatmaps_%s.png" % tag)
    sheet.save(path)
    print("\n  heatmaps saved: %s  (left: photo, right: where the model looked; bright = high attention)" % path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--per-grade", type=int, default=60, help="photos per grade; 0 = the whole split")
    ap.add_argument("--random", type=int, default=0, help="random sample of this many photos (natural grade mix); overrides --per-grade")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", help="labels.csv (image_id,grade) for a folder of photos")
    ap.add_argument("--images", help="folder holding <image_id>.jpg for --csv")
    ap.add_argument("--cache-dir", help="override where the cached 1536 px photos live")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--heatmaps", type=int, default=0, help="save attention heatmaps for this many photos")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    if args.csv and not args.images:
        sys.exit("--csv needs --images")

    device = get_device()
    banner("EARLY-STAGE DIABETIC RETINOPATHY: LIVE TEST ON PHOTOS WITH KNOWN ANSWERS")
    if device.type == "cuda":
        print("GPU: %s" % torch.cuda.get_device_name(0))
    else:
        print("device: %s" % device)
    results = [run_model(c, args, device, k + 1) for k, c in enumerate(args.checkpoint)]

    if len(results) > 1:
        banner("SIDE BY SIDE (same photos)")
        print("%-34s %9s %9s %9s %12s" % ("model", "accuracy", "macro-F1", "QWK", "Grade 1 found"))
        for r in results:
            g = r["gm"]
            print("%-34s %8.1f%% %9.3f %9.3f %11.1f%%" % (r["name"], 100 * g["accuracy"], g["macro_f1"], g["qwk"], 100 * g["g1_recall"]))
    print("\nDone. Files in: %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
