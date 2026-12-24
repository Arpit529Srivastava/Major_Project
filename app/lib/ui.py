"""Small HTML builders so the views stay readable. All numbers passed in come from real files."""
from __future__ import annotations

import html as _html
from pathlib import Path

import streamlit as st

from . import theme
from .fundus import to_data_uri  # noqa: F401  (re-exported for the views)

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def esc(s):
    return _html.escape(str(s))


def render(markup):
    """Render an HTML string. Blank lines are removed first (they would end the HTML block)."""
    cleaned = "\n".join(line for line in markup.split("\n") if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_css():
    css = (ASSETS / "style.css").read_text()
    st.markdown("<style>%s</style>" % css, unsafe_allow_html=True)


LOGO = """<svg width="38" height="38" viewBox="0 0 40 40" aria-hidden="true">
<defs><radialGradient id="lg" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#F2B04A" stop-opacity=".9"/><stop offset="1" stop-color="#C4562B" stop-opacity=".7"/></radialGradient></defs>
<circle cx="20" cy="20" r="17" fill="url(#lg)" stroke="#F2B04A" stroke-opacity=".5"/>
<path d="M20 20 L35 14 M20 20 L34 26 M20 20 L28 6 M20 20 L27 34" stroke="#3a0f06" stroke-width="1.2" stroke-linecap="round" opacity=".7"/>
<circle cx="20" cy="20" r="3.4" fill="#F7E1AE"/>
<path d="M3 3h8M3 3v8M37 3h-8M37 3v8M3 37h8M3 37v-8M37 37h-8M37 37v-8" stroke="#2FC4B2" stroke-width="1.4" fill="none" stroke-linecap="round"/></svg>"""

WARN_S = """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#F2B04A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 2.5 20h19z"/><path d="M12 10v5M12 17.6v.1"/></svg>"""
WARN = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F2B04A" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 2.5 20h19z"/><path d="M12 10v5M12 17.6v.1"/></svg>"""


def header(checkpoint_ok, pages):
    c1, c2 = st.columns([1, 1.15], gap="small")
    with c1:
        chip = ('<span class="dr-chip on"><i></i>live model</span>' if checkpoint_ok
                else '<span class="dr-chip warn"><i></i>demo mode</span>')
        render('<div class="dr-brand">%s<div><b>Early-stage DR detection</b><small>%s</small></div></div>' % (LOGO, chip))
    with c2:
        st.radio("Page", pages, horizontal=True, key="nav", label_visibility="collapsed")
    render("""<div class="dr-slim" role="note">%s<span><b>Research prototype.</b> Not a medical device and not for clinical use: do not use it to diagnose, screen or decide treatment.</span></div>""" % WARN_S)


def readout(value, label, tone=""):
    return '<div class="dr-readout %s"><div class="v">%s</div><div class="l">%s</div></div>' % (tone, value, label)


def figure(img_uri, caption="", ribbon=None, alt=""):
    rib = '<div class="dr-ribbon">%s</div>' % esc(ribbon) if ribbon else ""
    cap = "<figcaption>%s</figcaption>" % caption if caption else ""
    return '<figure class="dr-fig"><div class="frame"><img src="%s" alt="%s"/>%s</div>%s</figure>' % (
        img_uri, esc(alt), rib, cap)


def prob_rows(labels, values, colors, top_only_bold=True, cls=""):
    top = max(range(len(values)), key=lambda i: values[i])
    rows = []
    for i, (l, v, c) in enumerate(zip(labels, values, colors)):
        rows.append(
            '<div class="dr-prob %s %s"><span class="k">%s</span><span class="dr-track"><span class="dr-fill" '
            'style="--w:%.1f%%;background:%s"></span></span><span class="p">%.1f%%</span></div>'
            % (cls, "top" if (i == top and top_only_bold) else "", esc(l), 100 * v, c, 100 * v))
    return "".join(rows)


def compare_row(name, sub, base, mil, higher_is_better=True, fmt="%.3f", scale=1.0):
    """Two bars (baseline, MIL) and a delta. The winner's number is bold."""
    b_best = (base > mil) if higher_is_better else (base < mil)
    m_best = not b_best if base != mil else False
    d = mil - base
    good = (d > 0) == higher_is_better
    cls = "up" if good else "down"
    return (
        '<div class="dr-cmp"><div class="name">%s<small>%s</small></div><div class="bars">'
        '<div class="dr-brow %s"><span class="dr-track"><span class="dr-fill" style="--w:%.1f%%;background:%s"></span></span><span class="n">%s</span></div>'
        '<div class="dr-brow %s"><span class="dr-track"><span class="dr-fill" style="--w:%.1f%%;background:%s"></span></span><span class="n">%s</span></div>'
        '</div><div class="delta %s">%+.3f</div></div>'
        % (esc(name), esc(sub), "best" if b_best else "", 100 * base / scale, theme.PERI, fmt % base,
           "best" if m_best else "", 100 * mil / scale, theme.TEAL, fmt % mil, cls, d))


def footer():
    render("""<div class="dr-foot"><span>Dayananda Sagar College of Engineering, Dept. of ISE, 2026-27.
Team: Arpit Srivastava, Aditi, Astha Mishra, Hritik Kumar P. Guide: Prof. Vijetha.</span>
<span class="mono">Research prototype, not for clinical use.</span></div>""")
