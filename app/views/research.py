from __future__ import annotations

from lib import ui
from views import explain, limits, overview, results


def render():
    import streamlit as st

    ui.render('<h2 class="dr-h2 center" style="margin-top:.6rem!important">For researchers</h2>')
    ui.render('<p class="dr-small center">The detail behind the demo. Every figure is read from <span class="mono">results/</span>; nothing is rounded up.</p>')
    with st.expander("Results: tiled MIL against the baseline"):
        results.render()
    with st.expander("Method: why tiles, and the model pipeline"):
        overview.method()
    with st.expander("Explainability: how the heatmap is made"):
        explain.render()
    with st.expander("Limitations and roadmap"):
        limits.render()
