"""Early-Stage DR Detection: research web app.

Run from the project root:
    app/.venv/bin/streamlit run app/streamlit_app.py
or, with your own environment:
    pip install -r requirements-app.txt && streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Early-stage DR detection", page_icon="\U0001F441", layout="wide", initial_sidebar_state="collapsed")

from lib import data, ui  # noqa: E402
from views import home, research, tryit  # noqa: E402

PAGES = {"Home": home, "Try it": tryit, "For researchers": research}

ui.inject_css()
if "nav" not in st.session_state:
    st.session_state["nav"] = "Home"
ui.header(data.checkpoint_available(), list(PAGES))

try:
    PAGES[st.session_state["nav"]].render()
except Exception as e:  # show failures in the page, never a raw traceback wall
    ui.render('<div class="dr-errcard"><b>Something went wrong on this page.</b><br>%s: %s</div>' % (type(e).__name__, ui.esc(e)))
    with st.expander("Technical details"):
        st.exception(e)

ui.footer()
