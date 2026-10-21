"""Train any model in this project.

    python -m src.train --config configs/mil.yaml
    python -m src.train --config configs/mil.yaml --resume runs/mil_20261021_1200/last.pth

The test set is never touched here. Model selection uses validation only.
Each epoch writes last.pth (for resume) and, when validation improves, best.pth.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.config import base_parser, load_config
from src.data.datasets import build_dataset
from src.data.splits import load_splits
from src.engine import run_epoch
from src.losses import MultiTaskLoss
from src.metrics import grade_metrics, lesion_metrics, selection_score
from src.models.factory import build_model
from src.utils import get_device, s3_sync, seed_everything


def _worker_init(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)


def make_loader(cfg, df, train):
    ds = build_dataset(cfg, df, train)
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=train, drop_last=False,
                      num_workers=cfg["data"]["num_workers"], pin_memory=torch.cuda.is_available(),
                      persistent_workers=cfg["data"]["num_workers"] > 0, worker_init_fn=_worker_init)


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--resume", default=None, help="path to a last.pth to continue from")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    t = cfg["train"]

    seed_everything(cfg["seed"])
    device = get_device()
    if args.resume:
        run_dir = os.path.dirname(args.resume)
    else:
        name = cfg.get("run_name") or "%s_%s" % (cfg["config_name"], time.strftime("%Y%m%d_%H%M%S"))
        run_dir = os.path.join(cfg["output_dir"], name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print("Run folder:", run_dir, "| device:", device)

    splits = load_splits(cfg)
    train_loader = make_loader(cfg, splits["train"], train=True)
    val_loader = make_loader(cfg, splits["val"], train=False)
    print("Train %d images, val %d images" % (len(splits["train"]), len(splits["val"])))

    model = build_model(cfg).to(device)
    print("Parameters: {:,}".format(sum(p.numel() for p in model.parameters())))
    loss_fn = MultiTaskLoss(cfg, splits["train"], device).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=t["lr_factor"],
                                                           patience=t["lr_patience"], min_lr=t["min_lr"])
    scaler = torch.amp.GradScaler("cuda") if (t["amp"] and device.type == "cuda") else None

    start_epoch, best, bad_epochs, history = 1, -float("inf"), 0, []
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if scaler and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad_epochs, history = ck["epoch"] + 1, ck["best"], ck["bad_epochs"], ck["history"]
        print("Resumed from epoch %d (best %s = %.4f)" % (ck["epoch"], t["select_metric"], best))

    head = cfg["model"]["grade_head"]
    for epoch in range(start_epoch, t["epochs"] + 1):
        tic = time.time()
        tr, _ = run_epoch(model, train_loader, loss_fn, device, head, optimizer, scaler,
                          t["amp"], t["grad_accum"])
        va, arr = run_epoch(model, val_loader, loss_fn, device, head, log_every=0)
        gm = grade_metrics(arr["grade"], arr["pred"])
        lm = lesion_metrics(arr["lesions"], arr["lesion_probs"], cfg["lesions"])
        score = selection_score(t["select_metric"], gm, va["loss"])
        scheduler.step(score)
        lr = optimizer.param_groups[0]["lr"]

        row = {"epoch": epoch, "train_loss": tr["loss"], "val_loss": va["loss"],
               "val_grade_loss": va["grade_loss"], "val_lesion_loss": va["lesion_loss"],
               "val_accuracy": gm["accuracy"], "val_macro_f1": gm["macro_f1"], "val_qwk": gm["qwk"],
               "val_g1_recall": gm["g1_recall"], "val_lesion_auc": lm["mean_auc"],
               "score": score, "lr": lr, "minutes": (time.time() - tic) / 60}
        history.append(row)
        improved = score > best
        if improved:
            best, bad_epochs = score, 0
        else:
            bad_epochs += 1
        print("Epoch %02d/%d | train %.4f | val %.4f | macroF1 %.4f | G1 recall %.4f | QWK %.4f | "
              "lesion AUC %.4f | lr %.1e | %.1f min%s"
              % (epoch, t["epochs"], tr["loss"], va["loss"], gm["macro_f1"], gm["g1_recall"], gm["qwk"],
                 lm["mean_auc"], lr, row["minutes"], " | BEST" if improved else ""), flush=True)

        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict() if scaler else None,
                 "epoch": epoch, "best": best, "bad_epochs": bad_epochs, "history": history, "config": cfg}
        torch.save(state, os.path.join(run_dir, "last.pth"))
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "score": score, "config": cfg},
                       os.path.join(run_dir, "best.pth"))
            with open(os.path.join(run_dir, "best_val_metrics.json"), "w") as f:
                json.dump({"epoch": epoch, "grade": gm, "lesion": lm}, f, indent=2, default=float)
        pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)
        s3_sync(run_dir, cfg.get("s3_uri"))

        if bad_epochs >= t["early_stop_patience"]:
            print("Early stopping: %d epochs without improvement." % bad_epochs)
            break

    print("Done. Best validation %s = %.4f. Checkpoint: %s"
          % (t["select_metric"], best, os.path.join(run_dir, "best.pth")))


if __name__ == "__main__":
    main()
