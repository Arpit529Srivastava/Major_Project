from __future__ import annotations

import json

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from lib import data, fundus, samples, ui
from views.overview import GLYPHS

ASSETS = data.ROOT / "app" / "assets"


@st.cache_data(show_spinner=False)
def _hero_doc():
    s = samples.build("B")
    grid = [0.0] * 16
    size = s["image"].size[0]
    for (y, x, t, _), w in zip(s["tiles"], s["weights"]):
        grid[(y // t) * 4 + (x // t)] = float(w)
    mx = max(grid)
    grid = [g / mx * 0.55 for g in grid]
    doc = (ASSETS / "hero.html").read_text()
    return doc.replace("__WEIGHTS__", json.dumps(grid)).replace("__FALLBACK__", fundus.to_data_uri(s["image"]))


@st.cache_data(show_spinner=False)
def _stats_doc():
    mil, base = data.headline("mil"), data.headline("base")
    stats = [
        {"value": round(100 * mil["accuracy"], 1), "dec": 1, "unit": "%", "accent": False,
         "label": "of grades correct on %s unseen photos. The standard 224 px model gets %.1f%%." % ("{:,}".format(mil["n"]), 100 * base["accuracy"])},
        {"value": round(mil["qwk"], 3), "dec": 3, "unit": "QWK", "accent": False,
         "label": "agreement with human graders, where 1.0 is perfect. Errors are mostly one grade off."},
        {"value": round(100 * mil["g1_recall"], 1), "dec": 1, "unit": "%", "accent": True,
         "label": "of mild (Grade 1) cases found, the stage that is easiest to miss."},
    ]
    return (ASSETS / "stats.html").read_text().replace("__STATS__", json.dumps(stats))


def _go_try():
    st.session_state["nav"] = "Try it"


def render():
    base = data.headline("base")
    mil = data.headline("mil")
    c1, c2 = st.columns([1, 1.05], gap="large")
    with c1:
        ui.render("""<div class="dr-hero-l"><h1 class="dr-h1 big">Early-Stage Diabetic Retinopathy Detection</h1>
<p class="dr-lede">A deep-learning model that reads a retina photo tile by tile, and shows you where it looked.</p></div>""")
        b1, b2, _ = st.columns([1.25, 1, .5])
        with b1:
            st.button("Upload a retina photo", type="primary", key="cta_hero", on_click=_go_try, use_container_width=True)
        with b2:
            ui.render('<a class="dr-btn ghost" href="#how-it-works">How it works</a>')
    with c2:
        components.html(_hero_doc(), height=520)

    ui.render('<div id="how-it-works" class="dr-anchor"></div>')
    ui.render('<h2 class="dr-h2 center rv">How it works</h2>')
    steps = [
        ("photo", "Upload", "A colour photo of the retina. The app first checks that it really is one."),
        ("tiles", "Cut into tiles", "Up to 16 tiles, each kept at full detail so tiny red dots survive."),
        ("enc", "Read every tile", "One ConvNeXt-Tiny network scores each tile and learns how much it matters."),
        ("out", "See the result", "A grade from 0 to 4, seven lesion scores and a heatmap of where it looked."),
    ]
    items = "".join('<div class="dr-how"><div class="gl">%s</div><div class="k">%d</div><h3>%s</h3><p>%s</p></div>' % (GLYPHS[g], i + 1, t, d)
                    for i, (g, t, d) in enumerate(steps))
    ui.render('<div class="dr-howgrid rv">%s</div>' % items)

    ui.render('<h2 class="dr-h2 center rv" style="margin-top:4.5rem!important">What it achieves so far</h2>')
    components.html(_stats_doc(), height=210)
    ui.render("""<p class="dr-small center">One training run, tested once on held-out photos from the MMRDR dataset. The standard model finds more mild cases
(%.1f%%) but raises many more false alarms. The full, honest comparison is under For researchers.</p>""" % (100 * base["g1_recall"]))

    ui.render('<div class="dr-cta rv"><h2>Try it on a retina photo</h2><p>Watch each step of the analysis happen, then see the heatmap.</p></div>')
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        st.button("Upload a retina photo", type="primary", key="cta_foot", on_click=_go_try, use_container_width=True)
