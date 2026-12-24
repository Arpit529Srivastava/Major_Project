"""Scripted SAMPLE outputs for Demo mode.

Nothing in this module comes from a trained model. The images are synthetic drawings and the
probabilities are written by hand to show what the result panel looks like. The attention
weights are derived from where the drawn lesions sit, to illustrate how a heatmap should
behave, not to claim that the trained model behaves this way.
"""
from __future__ import annotations

import numpy as np
import streamlit as st

from . import fundus

SAMPLES = [
    {
        "key": "A", "title": "Sample A: no lesions drawn",
        "blurb": "A clean synthetic retina. Attention stays spread out because no tile stands out.",
        "kw": dict(seed=11, microaneurysms=0), "focus": (),
        "grade": [0.93, 0.05, 0.015, 0.003, 0.002],
        "lesion": [0.06, 0.03, 0.03, 0.01, 0.01, 0.01, 0.01],
    },
    {
        "key": "B", "title": "Sample B: a few microaneurysms",
        "blurb": "Fifteen tiny red dots drawn in the upper right. Invisible once the photo is shrunk to 224 px, "
                 "obvious in a full-detail tile.",
        "kw": dict(seed=21, microaneurysms=15, focus=((0.58, 0.30), (0.40, 0.70))), "focus": ((0.58, 0.30), (0.40, 0.70)),
        "grade": [0.13, 0.67, 0.17, 0.02, 0.01],
        "lesion": [0.84, 0.10, 0.12, 0.02, 0.01, 0.01, 0.01],
    },
    {
        "key": "C", "title": "Sample C: advanced disease",
        "blurb": "Many haemorrhages, exudates and new vessels across two regions.",
        "kw": dict(seed=31, microaneurysms=26, exudates=24, haemorrhages=16, neovessels=3,
                   focus=((0.35, 0.60), (0.58, 0.66), (0.45, 0.30))),
        "focus": ((0.35, 0.60), (0.58, 0.66), (0.45, 0.30)),
        "grade": [0.01, 0.03, 0.12, 0.34, 0.50],
        "lesion": [0.92, 0.78, 0.81, 0.35, 0.63, 0.12, 0.03],
    },
]


def _weights(tiles, size, focus, seed):
    rng = np.random.RandomState(seed)
    if not focus:
        w = np.exp(rng.normal(0, 0.25, len(tiles)))
    else:
        prox = []
        for y, x, t, _ in tiles:
            cx, cy = (x + t / 2) / size, (y + t / 2) / size
            prox.append(max(np.exp(-((cx - fx) ** 2 + (cy - fy) ** 2) / (2 * 0.13 ** 2)) for fx, fy in focus))
        w = np.exp(3.2 * np.array(prox) + rng.normal(0, 0.15, len(tiles)))
    return w / w.sum()


@st.cache_resource(show_spinner=False)
def build(key):
    spec = next(s for s in SAMPLES if s["key"] == key)
    size = 768
    img = fundus.synthetic_fundus(size, **spec["kw"])
    tiles = fundus.kept_tiles(img)
    weights = _weights(tiles, size, spec["focus"], seed=ord(key))
    return {"spec": spec, "image": img, "tiles": tiles, "weights": weights,
            "grade": np.array(spec["grade"]), "lesion": np.array(spec["lesion"])}
