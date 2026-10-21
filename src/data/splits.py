"""Create and freeze the MMRDR train / validation / test split, with a near-duplicate check.

Rules
- If MMRDR's official (patient-level) split is found, its test set is used unchanged.
- Validation is a stratified slice of the training side.
- Near-duplicate images (same eye photographed twice, re-saved copies) are found with a
  perceptual hash. Any train or validation image that near-duplicates a test image is moved
  out, so the test set never "sees" its twin during training.
Run once, then commit the CSVs in splits/ and never change them:
    python -m src.data.splits --config configs/base.yaml
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import base_parser, load_config
from src.data.mmrdr import load_mmrdr


def dhash(path, size=16):
    """Difference hash: robust to resizing and small brightness changes."""
    img = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


def _hash_or_none(path):
    try:
        return dhash(path)
    except Exception:
        return None


def near_duplicate_pairs(paths, max_distance=10, workers=8):
    """Return (i, j, distance) for image pairs whose hashes differ in <= max_distance bits."""
    with Pool(max(1, workers)) as pool:
        hashes = pool.map(_hash_or_none, list(paths), chunksize=64)
    ok = [i for i, h in enumerate(hashes) if h is not None]
    packed = np.stack([hashes[i] for i in ok])  # [n, 32] uint8
    popcount = np.array([bin(v).count("1") for v in range(256)], dtype=np.uint8)
    pairs = []
    for a in range(len(ok)):
        d = popcount[np.bitwise_xor(packed[a + 1:], packed[a])].sum(axis=1, dtype=np.int32)
        for b in np.where(d <= max_distance)[0]:
            pairs.append((ok[a], ok[a + 1 + b], int(d[b])))
    return pairs


def make_splits(cfg, check_duplicates=True):
    d = cfg["data"]
    df = load_mmrdr(d["root"], d["mmrdr_dir"])
    seed = cfg["seed"]

    if (df["official_split"] == "test").any():
        print("Using MMRDR's official train/test split.")
        test = df[df["official_split"] == "test"]
        rest = df[df["official_split"] == "train"]
    else:
        print("No official split found. Using a stratified 80/10/10 split (seed %d)." % seed)
        rest, test = train_test_split(df, test_size=0.1, stratify=df["grade"], random_state=seed)
    val_frac = d["val_fraction"] / (1 - (len(test) / len(df)))
    train, val = train_test_split(rest, test_size=min(val_frac, 0.5), stratify=rest["grade"],
                                  random_state=seed)
    split = pd.concat([train.assign(split="train"), val.assign(split="val"),
                       test.assign(split="test")], ignore_index=True)

    report = []
    if check_duplicates:
        paths = split["cache_path"] if "cache_path" in split and split["cache_path"].map(os.path.exists).all() \
            else split["path"]
        # 4 bits of 256 was chosen by visual inspection on MMRDR: pairs at distance 0 to 4 were the
        # same eye; pairs at 5 or more were different eyes that merely look alike.
        pairs = near_duplicate_pairs(paths, max_distance=d.get("duplicate_max_distance", 4),
                                     workers=d["num_workers"])
        drop = set()
        for i, j, dist in pairs:
            si, sj = split.at[i, "split"], split.at[j, "split"]
            report.append((split.at[i, "image_id"], si, split.at[j, "image_id"], sj, dist))
            if si != sj:
                if "test" in (si, sj):  # remove the non-test twin
                    drop.add(j if si == "test" else i)
                else:  # train vs val twin: keep both in train
                    split.loc[[i, j], "split"] = "train"
        print("Near-duplicate pairs found: %d; removed from train/val because of a test twin: %d"
              % (len(pairs), len(drop)))
        split = split.drop(index=sorted(drop)).reset_index(drop=True)
    return split, pd.DataFrame(report, columns=["image_a", "split_a", "image_b", "split_b", "hash_distance"])


def save_splits(split, report, split_dir):
    os.makedirs(split_dir, exist_ok=True)
    keep = [c for c in split.columns if c not in ("path", "cache_path")]
    for name in ["train", "val", "test"]:
        part = split[split["split"] == name][keep]
        part.to_csv(os.path.join(split_dir, "mmrdr_%s.csv" % name), index=False)
        counts = part["grade"].value_counts().sort_index().to_dict()
        print("  %-5s %5d images  grades %s" % (name, len(part), counts))
    report.to_csv(os.path.join(split_dir, "near_duplicates.csv"), index=False)


def load_splits(cfg):
    """Read the frozen split CSVs and attach image and cache paths for this machine."""
    from src.data.preprocess import cache_path_for
    d = cfg["data"]
    base = os.path.join(d["root"], d["mmrdr_dir"], "img")
    out = {}
    for name in ["train", "val", "test"]:
        path = os.path.join(d["split_dir"], "mmrdr_%s.csv" % name)
        if not os.path.exists(path):
            raise FileNotFoundError("%s missing; run: python -m src.data.splits --config %s"
                                    % (path, "configs/base.yaml"))
        df = pd.read_csv(path)
        df["path"] = [os.path.join(base, "%s.jpg" % i) for i in df["image_id"]]
        df["cache_path"] = [cache_path_for(cfg, "mmrdr", i) for i in df["image_id"]]
        out[name] = df
    return out


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--no-duplicate-check", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if os.path.exists(os.path.join(cfg["data"]["split_dir"], "mmrdr_test.csv")):
        raise SystemExit("Splits already exist in %s. They are frozen; delete them by hand only "
                         "if you really mean to re-split." % cfg["data"]["split_dir"])
    split, report = make_splits(cfg, check_duplicates=not args.no_duplicate_check)
    save_splits(split, report, cfg["data"]["split_dir"])


if __name__ == "__main__":
    main()
