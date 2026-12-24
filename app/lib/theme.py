"""Design tokens shared by the CSS, the SVG diagrams and the Plotly charts."""
from __future__ import annotations

INK = "#060A11"
DECK = "#0C121D"
DECK2 = "#111A29"
RULE = "#1B2638"
BONE = "#DCE5F0"
DIM = "#8393AB"
FAINT = "#56647C"
AMBER = "#F2B04A"      # Grade 1 / headline metric / attention
TEAL = "#2FC4B2"       # tiled MIL (proposed)
PERI = "#8F9BE0"       # ConvNeXt-Tiny baseline

# Okabe-Ito based ramp: distinguishable under the common colour-vision deficiencies,
# and every use is also labelled with text, never colour alone.
GRADE_COLORS = ["#56B4E9", "#F0E442", "#E69F00", "#D55E00", "#CC79A7"]
GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
GRADE_SHORT = ["0 none", "1 mild", "2 moderate", "3 severe", "4 PDR"]

LESION_LABELS = {
    "microaneurysm": "Microaneurysm",
    "hard_exudate": "Hard exudate",
    "intraretinal_hemorrhage": "Intraretinal haemorrhage",
    "vb_irma": "VB / IRMA",
    "neovascularization": "Neovascularisation",
    "vitreous_hemorrhage": "Vitreous haemorrhage",
    "retinal_detachment": "Retinal detachment",
}

MONO = "ui-monospace, 'SF Mono', 'JetBrains Mono', Menlo, Consolas, monospace"
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, Roboto, 'Helvetica Neue', sans-serif"
SERIF = "'Iowan Old Style', 'Palatino Linotype', Palatino, 'Book Antiqua', Georgia, serif"


def plotly_layout(height=360, **extra):
    """A transparent, grid-light layout that matches the dark console surface."""
    base = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, color=BONE, size=13),
        margin=dict(l=8, r=8, t=28, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=12, color=DIM), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=DECK2, bordercolor=RULE, font=dict(family=MONO, color=BONE, size=12)),
        xaxis=dict(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE, tickfont=dict(color=DIM),
                   title_font=dict(color=DIM, size=12)),
        yaxis=dict(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE, tickfont=dict(color=DIM),
                   title_font=dict(color=DIM, size=12)),
    )
    base.update(extra)
    return base
