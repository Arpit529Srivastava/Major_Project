"""Evaluate a trained checkpoint on MMRDR (val or test) or on an external dataset.

    python -m src.evaluate --checkpoint runs/<run>/best.pth --split val
    python -m src.evaluate --checkpoint runs/<run>/best.pth --split test        # once, at the end
    python -m src.evaluate --checkpoint runs/<run>/best.pth --dataset aptos     # external test

Writes metrics.json, confusion_matrix.csv and predictions.csv to runs/<run>/eval_<name>/.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from src.config import apply_overrides
from src.data.external import load_external
from src.data.preprocess import cache_path_for
from src.data.splits import load_splits
from src.engine import run_epoch
from src.losses import MultiTaskLoss
from src.metrics import grade_metrics, lesion_metrics
from src.models.factory import build_model
from src.train import make_loader
from src.utils import get_device


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--split", choices=["val", "test"])
    group.add_argument("--dataset", choices=["aptos", "idrid", "ddr", "messidor2"])
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override settings, e.g. data.root=/mnt/data data.num_workers=4")
    args = parser.parse_args()

    device = get_device()
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = apply_overrides(ck["config"], args.set)
    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}).to(device)
    model.load_state_dict(ck["model"])

    splits = load_splits(cfg)
    if args.split:
        name, df = "mmrdr_" + args.split, splits[args.split]
    else:
        name = args.dataset
        df = load_external(args.dataset, cfg["data"]["root"])
        df["cache_path"] = [cache_path_for(cfg, args.dataset, i) for i in df["image_id"]]
    loss_fn = MultiTaskLoss(cfg, splits["train"], device).to(device)
    loader = make_loader(cfg, df, train=False)
    res, arr = run_epoch(model, loader, loss_fn, device, cfg["model"]["grade_head"], log_every=0)

    gm = grade_metrics(arr["grade"], arr["pred"])
    out = {"checkpoint": args.checkpoint, "data": name, "loss": res["loss"], "grade": gm}
    has = arr["has_lesions"] > 0
    if has.any():
        out["lesion"] = lesion_metrics(arr["lesions"][has], arr["lesion_probs"][has], cfg["lesions"])

    out_dir = os.path.join(os.path.dirname(args.checkpoint), "eval_" + name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    pd.DataFrame(gm["confusion_matrix"], index=["true_%d" % g for g in range(5)],
                 columns=["pred_%d" % g for g in range(5)]).to_csv(os.path.join(out_dir, "confusion_matrix.csv"))
    pred = pd.DataFrame({"image_id": df["image_id"].values, "grade": arr["grade"], "pred": arr["pred"]})
    for g in range(5):
        pred["p%d" % g] = arr["probs"][:, g]
    pred.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    print("%s | n=%d | acc %.4f | bal acc %.4f | macro-F1 %.4f | QWK %.4f | G1 recall %.4f | "
          "referable sens %.4f spec %.4f" % (name, gm["n"], gm["accuracy"], gm["balanced_accuracy"],
                                              gm["macro_f1"], gm["qwk"], gm["g1_recall"],
                                              gm["referable_sensitivity"], gm["referable_specificity"]))
    print("Per-grade recall:", {g: round(v["recall"], 4) for g, v in gm["per_grade"].items()})
    print("Confusion matrix:\n", np.array(gm["confusion_matrix"]))
    print("Saved to", out_dir)


if __name__ == "__main__":
    main()
