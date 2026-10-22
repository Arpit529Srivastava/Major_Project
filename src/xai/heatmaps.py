"""Attention heatmaps for the tiled MIL model.

Each tile's attention weight is painted back onto the retina, smoothed, and overlaid on the photo,
so you can see which regions drove the grade prediction.

    python -m src.xai.heatmaps --checkpoint runs/tiled_mil/best.pth --split test --per-grade 2 --out heatmaps.png
"""
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter

from src.config import apply_overrides
from src.data.datasets import TiledDataset, load_retina
from src.data.splits import load_splits
from src.models.factory import build_model
from src.models.heads import grade_probabilities
from src.utils import get_device

GRADE_NAMES = ["0 none", "1 mild", "2 moderate", "3 severe", "4 PDR"]


def colormap(v):
    """Map values in [0, 1] to an RGB 'hot' style colour scale (black, red, yellow, white)."""
    v = np.clip(v, 0, 1)[..., None]
    r = np.clip(3 * v, 0, 1)
    g = np.clip(3 * v - 1, 0, 1)
    b = np.clip(3 * v - 2, 0, 1)
    return (np.concatenate([r, g, b], axis=-1) * 255).astype(np.uint8)


@torch.no_grad()
def attention_map(model, dataset, idx, device, head):
    item = dataset[idx]
    x = item["x"].unsqueeze(0).to(device)
    mask = item["tile_mask"].unsqueeze(0).to(device)
    out = model(x, mask)
    probs = grade_probabilities(out["grade_logits"], head)[0].cpu().numpy()
    attn = out["attention"][0].float().cpu().numpy()
    size, tile = dataset.retina_size, dataset.tile
    heat = np.zeros((size, size), np.float32)
    cover = np.zeros((size, size), np.float32)
    for (y, x0), a, m in zip(item["tile_coords"].numpy(), attn, item["tile_mask"].numpy()):
        if m:
            heat[y:y + tile, x0:x0 + tile] += a
            cover[y:y + tile, x0:x0 + tile] += 1
    heat = np.where(cover > 0, heat / np.maximum(cover, 1), 0)
    return heat, probs, attn[item["tile_mask"].numpy()]


def overlay(img, heat, alpha=0.55):
    """Scale from the least to the most attended tile, keep it inside the retina, blend onto the photo."""
    retina = np.asarray(img.convert("L")) > 10
    inside = heat[retina & (heat > 0)]
    lo, hi = (inside.min(), inside.max()) if inside.size else (0.0, 1.0)
    h = np.clip((heat - lo) / max(hi - lo, 1e-8), 0, 1)
    h_img = Image.fromarray((h * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=heat.shape[0] // 14))
    h = np.asarray(h_img, np.float32) / 255 * retina
    col = colormap(h)
    base = np.asarray(img.convert("RGB"), np.float32)
    w = (alpha * h)[..., None]
    return Image.fromarray((base * (1 - w) + col * w).astype(np.uint8))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--per-grade", type=int, default=2, help="examples per true grade")
    p.add_argument("--ids", nargs="*", help="specific image ids instead of automatic choice")
    p.add_argument("--out", default="heatmaps.png")
    p.add_argument("--thumb", type=int, default=320)
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()

    device = get_device()
    ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
    cfg = apply_overrides(ck["config"], a.set)
    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}).to(device).eval()
    model.load_state_dict(ck["model"])
    df = load_splits(cfg)[a.split]
    if a.ids:
        df = df[df["image_id"].isin(a.ids)]
    else:
        df = pd.concat([g.sample(min(a.per_grade, len(g)), random_state=0) for _, g in df.groupby("grade")])
    df = df.reset_index(drop=True)
    t = cfg["tiles"]
    ds = TiledDataset(df, cfg["data"]["retina_size"], t["size"], t["stride"], t["min_retina_fraction"],
                      t["max_tiles"], train=False)

    T = a.thumb
    sheet = Image.new("RGB", (2 * T + 10, len(df) * (T + 34)), "white")
    d = ImageDraw.Draw(sheet)
    rows = []
    for i in range(len(df)):
        heat, probs, attn = attention_map(model, ds, i, device, cfg["model"]["grade_head"])
        img = load_retina(df.iloc[i], cfg["data"]["retina_size"])
        y = i * (T + 34)
        sheet.paste(img.resize((T, T)), (0, y + 30))
        sheet.paste(overlay(img, heat).resize((T, T)), (T + 10, y + 30))
        pred = int(probs.argmax())
        d.text((4, y + 4), "%s | true %s | predicted %s (%.0f%%) | top tile weight %.2f"
               % (df.iloc[i]["image_id"], GRADE_NAMES[int(df.iloc[i]["grade"])], GRADE_NAMES[pred],
                  100 * probs[pred], attn.max()), fill="black")
        rows.append((df.iloc[i]["image_id"], int(df.iloc[i]["grade"]), pred, float(probs[pred]), float(attn.max())))
    sheet.save(a.out)
    for r in rows:
        print("%s true %d pred %d conf %.2f max_attn %.2f" % r)
    print("saved", a.out)


if __name__ == "__main__":
    main()
