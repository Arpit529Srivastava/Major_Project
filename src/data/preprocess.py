"""Crop the black border around the retina, pad to a square and cache at a fixed size.

Doing this once (instead of every epoch) keeps training fast, because full-size fundus
photos are large. Run:
    python -m src.data.preprocess --config configs/mil.yaml --datasets mmrdr aptos idrid ddr
"""
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

from src.config import base_parser, load_config

BORDER_THRESHOLD = 10  # grey level below which a pixel counts as black background


def crop_retina(img, size, threshold=BORDER_THRESHOLD):
    """Return a square RGB image of side `size` that tightly contains the retina."""
    img = img.convert("RGB")
    grey = np.asarray(img.convert("L"))
    mask = grey > threshold
    if mask.sum() > 0.05 * mask.size:
        ys, xs = np.where(mask)
        img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = img.size
    side = max(w, h)
    square = Image.new("RGB", (side, side), (0, 0, 0))
    square.paste(img, ((side - w) // 2, (side - h) // 2))
    return square.resize((size, size), Image.BICUBIC)


def cache_path_for(cfg, dataset, image_id):
    return os.path.join(cfg["data"]["cache_dir"], "%s_%d" % (dataset, cfg["data"]["retina_size"]),
                        "%s.jpg" % image_id)


def _process(row, size):
    src, dst = row
    if os.path.exists(dst):
        return dst, None
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        crop_retina(Image.open(src), size).save(dst, quality=95)
        return dst, None
    except Exception as exc:  # report and continue, one bad file should not stop the run
        return dst, "%s: %s" % (src, exc)


def build_cache(cfg, df, workers=8):
    """Add a cache_path column to df and write any missing cached images."""
    df = df.copy()
    df["cache_path"] = [cache_path_for(cfg, d, i) for d, i in zip(df["dataset"], df["image_id"])]
    jobs = list(zip(df["path"], df["cache_path"]))
    fn = partial(_process, size=cfg["data"]["retina_size"])
    errors = []
    with Pool(max(1, workers)) as pool:
        for k, (_, err) in enumerate(pool.imap_unordered(fn, jobs, chunksize=16), 1):
            if err:
                errors.append(err)
            if k % 1000 == 0:
                print("  cached %d / %d" % (k, len(jobs)))
    if errors:
        print("%d images failed, first few:" % len(errors))
        for e in errors[:5]:
            print("   ", e)
    return df


def main():
    from src.data.external import load_external
    from src.data.mmrdr import load_mmrdr

    parser = base_parser(__doc__)
    parser.add_argument("--datasets", nargs="+", default=["mmrdr"])
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    for name in args.datasets:
        df = load_mmrdr(cfg["data"]["root"], cfg["data"]["mmrdr_dir"]) if name == "mmrdr" \
            else load_external(name, cfg["data"]["root"])
        print("[%s] %d images -> cache" % (name, len(df)))
        df = build_cache(cfg, df, workers=cfg["data"]["num_workers"])
        out = os.path.join(cfg["data"]["cache_dir"], "%s_%d_index.csv" % (name, cfg["data"]["retina_size"]))
        df.to_csv(out, index=False)
        print("[%s] index written to %s" % (name, out))


if __name__ == "__main__":
    main()
