from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lib import fundus, samples, theme, ui


def weight_grid(s):
    """Tile weights laid out on the 4 x 4 grid; dropped tiles stay empty."""
    size = s["image"].size[0]
    t = s["tiles"][0][2]
    n = size // t
    z = np.full((n, n), np.nan)
    for (y, x, _, _), w in zip(s["tiles"], s["weights"]):
        z[y // t, x // t] = w
    return z


def render():
    ui.render('<h2 class="dr-h2" style="margin-top:.4rem!important">How the heatmap is made</h2>')
    ui.render("""<p class="dr-sub">The map is not a separate explanation method bolted on afterwards. The model already decides how much each tile counts, and the map simply draws those weights.</p>""")

    a, b = st.columns([1.1, 1], gap="large")
    with a:
        ui.render("""<div class="dr-steps">
<div class="dr-step"><div><b>Each tile becomes a feature vector</b><span>The shared ConvNeXt-Tiny encoder turns every 384-pixel tile into a vector <code>h</code>.</span></div></div>
<div class="dr-step"><div><b>Gated attention scores each tile</b><span>A small network gives every tile a score, and a softmax over the tiles turns the scores into weights <code>a</code> that sum to 1.
Padding tiles are masked out.</span></div></div>
<div class="dr-step"><div><b>The weights decide the grade</b><span>The photo's feature is the weighted sum of its tiles. Both the grade head and the lesion head read that sum,
so a tile with a large weight really did contribute more to the answer.</span></div></div>
<div class="dr-step"><div><b>Weights are painted back onto the retina</b><span>Each weight fills its tile's block on the 1536 px canvas; where tiles overlap the values are averaged.</span></div></div>
<div class="dr-step"><div><b>Scale, smooth, blend</b><span>Values are stretched from the least to the most attended tile inside the retina, blurred with a Gaussian (radius one fourteenth of the image),
masked to the retina and blended onto the photo with a black-red-yellow-white colour scale.</span></div></div>
</div>""")
        ui.render("""<div class="dr-eq">s<sub>i</sub> = w<sup>T</sup> ( tanh(V h<sub>i</sub>) &#8857; sigmoid(U h<sub>i</sub>) )<br>
a<sub>i</sub> = softmax<sub>i</sub>( s<sub>i</sub> )&nbsp;&nbsp;&nbsp;&nbsp;z = &#931;<sub>i</sub> a<sub>i</sub> h<sub>i</sub></div>
<p class="dr-small" style="margin-top:.5rem">Gated attention pooling, Ilse et al. (2018); implemented in <span class="mono">src/models/mil.py</span>.</p>""")
    with b:
        ui.render('<div class="dr-flag" style="margin-bottom:.8rem"><b>Illustration on a synthetic retina.</b> The weights below are scripted to sit on the lesions that were drawn. They show the shape of the output, not how the trained model behaves.</div>')
        keys = {s["key"]: s["title"] for s in samples.SAMPLES}
        pick = st.radio("Example", list(keys), index=1, format_func=lambda k: keys[k].split(":")[0], horizontal=True, key="ex_pick")
        s = samples.build(pick)
        mode = st.radio("View", ["Heatmap", "Tile weights"], horizontal=True, key="ex_view")
        if mode == "Heatmap":
            heat = fundus.attention_heat(s["image"].size[0], s["tiles"], s["weights"])
            img = fundus.draw_tile_grid(fundus.overlay(s["image"], heat), s["tiles"], s["weights"], top_k=3)
            ui.render(ui.figure(ui.to_data_uri(img), "Smoothed attention with the three heaviest tiles boxed.", ribbon="SAMPLE: synthetic image", alt="Sample heatmap"))
        else:
            z = weight_grid(s)
            fig = go.Figure(go.Heatmap(z=z, text=np.where(np.isnan(z), "", np.char.mod("%.0f%%", 100 * np.nan_to_num(z))), texttemplate="%{text}",
                                       textfont=dict(family=theme.MONO, size=13), colorscale=[[0, "#0B1320"], [0.5, "#8A4B12"], [1, theme.AMBER]],
                                       showscale=False, xgap=4, ygap=4, hovertemplate="row %{y}, column %{x}<br>weight %{z:.1%}<extra></extra>"))
            fig.update_layout(**theme.plotly_layout(height=360, margin=dict(l=4, r=4, t=4, b=4),
                              xaxis=dict(visible=False), yaxis=dict(visible=False, autorange="reversed", scaleanchor="x")))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key="wgrid")
            ui.render('<p class="dr-small">Empty cells are tiles dropped for being mostly background. Weights across kept tiles sum to 100%.</p>')

    ui.render('<h2 class="dr-h2">How to read it</h2>')
    ui.render("""<div class="dr-grid c2"><div class="dr-card flat"><div class="dr-h3">What it tells you</div><div class="dr-prose"><p>Which regions of the photo the model leaned on most when it chose the grade.
For a mild case that should be where the microaneurysms are, and a clinician can check that by eye.</p></div></div>
<div class="dr-card flat"><div class="dr-h3">What it does not tell you</div><div class="dr-prose"><p>It is not a lesion outline: each cell is a 384-pixel tile, a quarter of the retina's width, then smoothed.
It does not prove the model is right, and a bright tile is not a diagnosis. Whether the map lands on real lesions has not been measured yet.</p></div></div></div>""")

    ui.render('<h2 class="dr-h2">Scoring the heatmaps against doctors</h2>')
    ui.render("""<div class="dr-callout"><b>Planned, not done.</b> No heatmap in this project has been scored against expert annotations yet.
Until it is, treat the maps as a visual aid, not as evidence.</div>""")
    steps = [("Pick test photos", "that come with expert lesion masks (DDR)"), ("Run the model", "tiled MIL, grade and tile weights"),
             ("Build the heatmap", "tile attention, and Grad-CAM for comparison"), ("Compare with the mask", "where does the heat fall?"),
             ("Report scores", "pointing game and IoU / hit rate")]
    ui.render('<div class="dr-card flat" style="margin-top:1rem">%s</div>' % "".join(
        '<div class="dr-row"><span><b>%s</b><span class="d">%s</span></span><span class="dr-pill plan">planned</span></div>' % (t, d) for t, d in steps))
    ui.render("""<p class="dr-small" style="margin-top:.8rem">Pointing game: does the hottest point of the map fall inside an annotated lesion? IoU: how much a thresholded map overlaps the lesion mask, relative to their union.
Because the map is tile-sized, IoU is expected to be low even for a good model, so the pointing game is likely the fairer test.</p>""")
