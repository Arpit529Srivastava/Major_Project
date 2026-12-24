from __future__ import annotations

import hashlib

import streamlit as st
import streamlit.components.v1 as components

from lib import data, player, samples, ui

SCENARIOS = {s["key"]: s["title"].split(": ", 1)[1].capitalize() for s in samples.SAMPLES}


def _error(title, detail):
    ui.render('<div class="dr-errcard"><b>%s</b><br>%s</div>' % (ui.esc(title), ui.esc(detail)))


def _use_sample():
    st.session_state["use_sample"] = True
    st.session_state["auto_run_sample"] = True


def render():
    live = data.checkpoint_available()
    ui.render('<h2 class="dr-h2 center" style="margin-top:.6rem!important">Try it on a retina photo</h2>')
    if live:
        ui.render('<p class="dr-small center"><span class="dr-pill done">live mode</span> The trained checkpoint is loaded; uploaded photos are graded by the real model.</p>')
    else:
        ui.render("""<p class="dr-small center"><span class="dr-pill next">demo mode</span> No trained model is loaded on this machine.
The photo check, crop and tile grid are real. The scores are scripted placeholders, always stamped <b>Sample output</b>.</p>""")

    _, mid, _ = st.columns([1, 2.2, 1])
    with mid:
        upload = st.file_uploader("Drop a colour fundus photo here (JPG, PNG or TIFF, up to 25 MB)", type=["jpg", "jpeg", "png", "tif", "tiff"],
                                  key="upload", help="The photo stays in this session's memory and is not saved by the app.")
        scenario = "B"
        if not live:
            scenario = st.selectbox("Placeholder scores to show", list(SCENARIOS), format_func=lambda k: "Sample %s: %s" % (k, SCENARIOS[k]),
                                    index=1, key="scenario", help="Only used in demo mode. These scores do not come from the photo.")
        r1, r2 = st.columns(2)
        with r1:
            run = st.button("Run analysis", type="primary", use_container_width=True, disabled=upload is None and not st.session_state.get("use_sample"), key="run_btn")
        with r2:
            st.button("Use a sample retina", use_container_width=True, on_click=_use_sample, key="sample_btn",
                      disabled=live, help="A synthetic drawing, for trying the flow without a photo (demo mode only).")

    synthetic = False
    if upload is not None:
        st.session_state["use_sample"] = False
        raw = upload.getvalue()
    elif st.session_state.get("use_sample") and not live:
        synthetic = True
        raw = player.synthetic_bytes(scenario)
        run = run or st.session_state.pop("auto_run_sample", False)
    else:
        ui.render('<p class="dr-small center" style="margin-top:1.4rem">Upload a photo to begin. Nothing runs until you press Run analysis.</p>')
        return

    key = hashlib.md5(raw).hexdigest() + scenario + str(synthetic)
    if run:
        st.session_state["ran"] = key
    if st.session_state.get("ran") != key:
        return

    try:
        with st.spinner("Preparing the analysis..."):
            D = player.build(raw, scenario, synthetic)
    except Exception as e:  # unreadable file, model failure, ...
        _error("The analysis could not run.", "%s: %s" % (type(e).__name__, e))
        return
    components.html(player.html(D), height=840, scrolling=False)
