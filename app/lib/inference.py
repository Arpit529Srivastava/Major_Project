"""Live inference with the trained tiled-MIL checkpoint (only if runs/tiled_mil/best.pth exists).

torch is imported lazily inside load_model(), so the app starts on a laptop without torch.
The preprocessing mirrors src/data/datasets.py: crop the border, resize the retina to
data.retina_size, cut tiles of tiles.size, keep tiles that are >= tiles.min_retina_fraction retina,
cap at tiles.max_tiles, normalise with ImageNet statistics.

NOTE: this code path could not be exercised on the development laptop (no checkpoint, no torch).
"""
from __future__ import annotations

import sys

import numpy as np
import streamlit as st

from . import data, fundus

DISPLAY = 768


@st.cache_resource(show_spinner="Loading tiled MIL checkpoint...")
def load_model():
    import torch  # lazy: only reached when a checkpoint exists

    if str(data.ROOT) not in sys.path:
        sys.path.insert(0, str(data.ROOT))
    from src.models.factory import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    ck = torch.load(str(data.CKPT), map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}).to(device).eval()
    model.load_state_dict(ck["model"])
    return {"model": model, "cfg": cfg, "device": device, "epoch": ck.get("epoch")}


def predict(pil_img):
    """Run the checkpoint on one PIL image. Returns the same dict shape as lib.samples.build()."""
    import torch

    if str(data.ROOT) not in sys.path:
        sys.path.insert(0, str(data.ROOT))
    from src.data.tiling import make_tiles
    from src.models.heads import grade_probabilities

    bundle = load_model()
    model, cfg, device = bundle["model"], bundle["cfg"], bundle["device"]
    R = cfg["data"]["retina_size"]
    t = cfg["tiles"]
    retina = fundus.crop_retina(pil_img, R)
    arr = np.asarray(retina, np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    tensor = torch.from_numpy(((arr - mean) / std).transpose(2, 0, 1).copy())
    mask = np.asarray(retina.convert("L")) > fundus.BORDER_THRESHOLD
    tiles, coords = make_tiles(tensor, t["size"], t["stride"], t["min_retina_fraction"],
                               max_tiles=t["max_tiles"], randomize=False, retina_mask=mask)
    with torch.no_grad():
        out = model(tiles.unsqueeze(0).to(device), torch.ones(1, tiles.shape[0], dtype=torch.bool, device=device))
        probs = grade_probabilities(out["grade_logits"], cfg["model"]["grade_head"])[0].cpu().numpy()
        lesions = torch.sigmoid(out["lesion_logits"].float())[0].cpu().numpy()
        attn = out["attention"][0].float().cpu().numpy()
    k = DISPLAY / float(R)
    boxes = []
    for (y, x), c in zip(coords.numpy().tolist(), range(len(coords))):
        retina_frac = float(mask[y:y + t["size"], x:x + t["size"]].mean())
        boxes.append((int(round(y * k)), int(round(x * k)), int(round(t["size"] * k)), retina_frac))
    return {"image": retina.resize((DISPLAY, DISPLAY), fundus.Image.BICUBIC), "tiles": boxes,
            "weights": attn / attn.sum(), "grade": probs, "lesion": lesions, "epoch": bundle["epoch"]}
