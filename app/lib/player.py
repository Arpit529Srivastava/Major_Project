"""Builds the payload for the animated analysis player (assets/player.html)."""
from __future__ import annotations

import io
import json

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from . import data, demo as demo_mod, fundus, samples, theme, validity

DISPLAY = 768
ASSETS = data.ROOT / "app" / "assets"


def heat_rgba(img, heat):
    """Heat-only RGBA layer (same scaling as src/xai/heatmaps.overlay) so the page can blend it with a slider."""
    from PIL import ImageFilter

    retina = np.asarray(img.convert("L")) > fundus.BORDER_THRESHOLD
    inside = heat[retina & (heat > 0)]
    lo, hi = (inside.min(), inside.max()) if inside.size else (0.0, 1.0)
    h = np.clip((heat - lo) / max(hi - lo, 1e-8), 0, 1)
    h_img = Image.fromarray((h * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=heat.shape[0] // 14))
    h = np.asarray(h_img, np.float32) / 255 * retina
    rgb = fundus.hot(h)
    alpha = (np.clip(h * 1.25, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def _bbox_fraction(img):
    grey = np.asarray(img.convert("L"))
    mask = grey > fundus.BORDER_THRESHOLD
    if mask.sum() > 0.05 * mask.size:
        ys, xs = np.where(mask)
        h, w = mask.shape
        return [float(xs.min()) / w, float(ys.min()) / h, float(xs.max() + 1) / w, float(ys.max() + 1) / h]
    return [0.0, 0.0, 1.0, 1.0]


def _orig_small(img, side=900):
    s = side / float(max(img.size))
    return img if s >= 1 else img.resize((max(1, int(img.size[0] * s)), max(1, int(img.size[1] * s))), Image.LANCZOS)


@st.cache_data(show_spinner=False, max_entries=6)
def _geometry(raw):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    check = validity.check_fundus(img)
    small = _orig_small(img)
    out = {"check": check, "orig": fundus.to_data_uri(small), "origW": small.size[0], "origH": small.size[1]}
    if check["ok"]:
        retina = fundus.crop_retina(img, fundus.RETINA_SIZE)
        tiles = fundus.kept_tiles(retina)
        k = DISPLAY / float(fundus.RETINA_SIZE)
        shown = [(int(round(y * k)), int(round(x * k)), int(round(t * k)), f) for y, x, t, f in tiles]
        out.update(bbox=_bbox_fraction(img), crop_img=retina.resize((DISPLAY, DISPLAY), Image.BICUBIC), tiles=shown)
    return out


def build(raw, scenario="B", synthetic=False, filename=None):
    """Return the JSON-ready dict for the player. In demo mode scores come from the chosen scripted sample."""
    geo = _geometry(raw)
    live = data.checkpoint_available() and not synthetic
    info = None if (live or synthetic) else demo_mod.identify(raw, filename)
    D = {"checks": geo["check"]["checks"], "valid": geo["check"]["ok"], "reason": geo["check"]["reason"],
         "orig": geo["orig"], "origW": geo["origW"], "origH": geo["origH"],
         "gradeNames": theme.GRADE_NAMES, "gradeShort": theme.GRADE_SHORT, "colors": theme.GRADE_COLORS,
         "lesions": list(theme.LESION_LABELS.values()), "kind": "live" if live else "sample", "badge": "", "delay": 0}
    if not geo["check"]["ok"]:
        D.update(crop="", heat="", tiles=[], weights=[], grade=[0] * 5, lesion=[0] * 7, bbox=[0, 0, 1, 1], sample=False, ribText="")
        return D
    crop_img, tiles = geo["crop_img"], geo["tiles"]
    if live:
        from . import inference

        pil = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        out = inference.predict(pil)
        tiles, weights, grade, lesion = out["tiles"], np.asarray(out["weights"]), out["grade"], out["lesion"]
        sample = False
    elif info:
        weights = demo_mod.weights(tiles, DISPLAY, info)
        grade, lesion = demo_mod.scores(info)
        sample = True
    else:
        spec = next(s for s in samples.SAMPLES if s["key"] == scenario)
        weights = samples._weights(tiles, DISPLAY, spec["focus"], seed=ord(scenario))
        grade, lesion, sample = np.array(spec["grade"]), np.array(spec["lesion"]), True
    heat = fundus.attention_heat(DISPLAY, tiles, weights)
    D.update(
        crop=fundus.to_data_uri(crop_img), heat=fundus.to_data_uri(heat_rgba(crop_img, heat), "PNG"), bbox=geo["bbox"],
        tiles=[{"x": x / DISPLAY, "y": y / DISPLAY, "s": t / DISPLAY, "f": round(f, 3)} for y, x, t, f in tiles],
        weights=[float(w) for w in weights], grade=[float(g) for g in grade], lesion=[float(v) for v in lesion], sample=sample,
        ribText=("SAMPLE OUTPUT: synthetic photo" if synthetic else "SAMPLE OUTPUT: not a prediction") if sample else "")
    if info:
        D.update(kind="demo", badge=demo_mod.BADGE, ribText=demo_mod.BADGE, delay=demo_mod.delay_seconds(),
                 demoId=info["id"])
    elif sample:
        D.update(badge="SAMPLE OUTPUT \u00b7 not a prediction")
    return D


def html(D, height=820):
    tpl = (ASSETS / "player.html").read_text()
    return tpl.replace("__DATA__", json.dumps(D).replace("</", "<\\/"))


def synthetic_bytes(key):
    img = samples.build(key)["image"]
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()
