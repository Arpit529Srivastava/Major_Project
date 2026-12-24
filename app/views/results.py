from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lib import data, theme, ui

METRIC_CHOICES = {
    "Grade 1 recall (validation)": ("val_g1_recall", "Recall of mild cases"),
    "QWK (validation)": ("val_qwk", "QWK"),
    "Accuracy (validation)": ("val_accuracy", "Accuracy"),
    "Macro-F1 (validation)": ("val_macro_f1", "Macro-F1"),
    "Validation loss": ("val_loss", "Loss"),
    "Training loss": ("train_loss", "Loss"),
}


def confusion_figure(key, mode):
    cm = data.confusion(key)
    rowpct = cm / cm.sum(axis=1, keepdims=True)
    z = rowpct
    text = [["%d" % cm[i, j] if mode == "Counts" else "%.0f%%" % (100 * rowpct[i, j]) for j in range(5)] for i in range(5)]
    tone = theme.TEAL if key == "mil" else theme.PERI
    labels = list(theme.GRADE_SHORT)
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, text=text, texttemplate="%{text}", textfont=dict(family=theme.MONO, size=13),
        colorscale=[[0, "#0B1320"], [1, tone]], zmin=0, zmax=1, showscale=False, xgap=3, ygap=3,
        customdata=cm, hovertemplate="true %{y}<br>predicted %{x}<br>%{customdata} photos (%{z:.1%} of that true grade)<extra></extra>"))
    fig.add_shape(type="rect", x0=-0.5, x1=4.5, y0=0.5, y1=1.5, line=dict(color=theme.AMBER, width=2))
    fig.update_layout(**theme.plotly_layout(
        height=370, margin=dict(l=8, r=8, t=8, b=8),
        xaxis=dict(title="predicted grade", side="bottom", tickfont=dict(size=11, color=theme.DIM), showgrid=False),
        yaxis=dict(title="true grade", autorange="reversed", tickfont=dict(size=11, color=theme.DIM), showgrid=False)))
    return fig


def curve_figure(col, ylabel):
    fig = go.Figure()
    for key, color in (("base", theme.PERI), ("mil", theme.TEAL)):
        h = data.history(key)
        sel = data.selected_epoch(key)
        fig.add_trace(go.Scatter(x=h["epoch"], y=h[col], mode="lines+markers", name=data.MODELS[key]["long"],
                                 line=dict(color=color, width=2.4), marker=dict(size=6),
                                 hovertemplate="epoch %{x}<br>%{y:.3f}<extra>" + data.MODELS[key]["label"] + "</extra>"))
        row = h[h["epoch"] == sel].iloc[0]
        fig.add_trace(go.Scatter(x=[sel], y=[row[col]], mode="markers", showlegend=False,
                                 marker=dict(size=15, color="rgba(0,0,0,0)", line=dict(color=theme.AMBER, width=2)),
                                 hovertemplate="checkpoint kept: epoch %d<extra></extra>" % sel))
    fig.update_layout(**theme.plotly_layout(height=360, xaxis=dict(title="epoch", dtick=1, gridcolor=theme.RULE, tickfont=dict(color=theme.DIM)),
                                           yaxis=dict(title=ylabel, gridcolor=theme.RULE, tickfont=dict(color=theme.DIM)),
                                           hovermode="x unified"))
    return fig


def recall_figure():
    fig = go.Figure()
    for key, color in (("base", theme.PERI), ("mil", theme.TEAL)):
        pg = data.test_metrics(key)["grade"]["per_grade"]
        fig.add_trace(go.Bar(x=list(theme.GRADE_SHORT),
                             y=[pg[str(i)]["recall"] for i in range(5)], name=data.MODELS[key]["long"], marker_color=color,
                             text=["%.2f" % pg[str(i)]["recall"] for i in range(5)], textposition="outside",
                             textfont=dict(family=theme.MONO, size=11, color=theme.DIM), cliponaxis=False))
    fig.update_layout(**theme.plotly_layout(height=340, barmode="group", bargap=0.28,
                                           yaxis=dict(range=[0, 1.1], title="recall", gridcolor=theme.RULE, tickfont=dict(color=theme.DIM)),
                                           xaxis=dict(showgrid=False, tickfont=dict(color=theme.DIM))))
    return fig


def lesion_figure():
    names = list(theme.LESION_LABELS)
    fig = go.Figure()
    for key, color in (("base", theme.PERI), ("mil", theme.TEAL)):
        pl = data.test_metrics(key)["lesion"]["per_lesion"]
        fig.add_trace(go.Bar(y=[theme.LESION_LABELS[n] for n in names], x=[pl[n]["auc"] for n in names], orientation="h",
                             name=data.MODELS[key]["long"], marker_color=color,
                             text=["%.3f" % pl[n]["auc"] for n in names], textposition="outside",
                             textfont=dict(family=theme.MONO, size=11, color=theme.DIM), cliponaxis=False))
    fig.update_layout(**theme.plotly_layout(height=420, barmode="group", bargap=0.3,
                                           xaxis=dict(range=[0.9, 1.012], title="AUC (1.0 = perfect ranking)", gridcolor=theme.RULE, tickfont=dict(color=theme.DIM)),
                                           yaxis=dict(autorange="reversed", showgrid=False, tickfont=dict(color=theme.BONE))))
    return fig


def render():
    mil, base = data.headline("mil"), data.headline("base")
    cm_m, cm_b = data.confusion("mil"), data.confusion("base")
    n = mil["n"]

    ui.render('<h2 class="dr-h2" style="margin-top:.4rem!important">Tiled MIL against the baseline</h2>')
    ui.render('<p class="dr-sub">Both models were trained on the same frozen MMRDR split and scored once on the same <span class="mono">%s</span> held-out test photos. '
              'Every number on this page is read from <span class="mono">results/</span>.</p>' % "{:,}".format(n))

    rows = [
        ("Accuracy", "share of photos given the right grade", "accuracy"),
        ("Macro-F1", "average over the five grades, so rare grades count equally", "macro_f1"),
        ("QWK", "agreement with graders; far-off mistakes cost more", "qwk"),
        ("Grade 1 recall", "mild cases found (the headline metric)", "g1_recall"),
        ("Grade 1 precision", "of photos called mild, how many really are", "g1_precision"),
        ("Microaneurysm AUC", "ranking quality for the lesion that defines Grade 1", "ma_auc"),
    ]
    body = "".join(ui.compare_row(nm, sub, base[k], mil[k]) for nm, sub, k in rows)
    ui.render("""<div class="dr-card"><div class="dr-legend"><span><i style="background:%s"></i>%s</span><span><i style="background:%s"></i>%s</span>
<span style="margin-left:auto">delta = tiled MIL minus baseline</span></div>%s</div>""" % (
        theme.PERI, data.MODELS["base"]["long"], theme.TEAL, data.MODELS["mil"]["long"], body))

    fa_b, fa_m = cm_b[0, 1], cm_m[0, 1]
    h0 = int(cm_m[0].sum())
    hist = data.history("mil")
    lo, hi = hist["val_g1_recall"].min(), hist["val_g1_recall"].max()
    ui.render("""<div class="dr-callout" style="margin-top:1rem"><p style="margin:0"><b>Read this before quoting Grade 1 recall.</b>
The baseline finds more mild cases (<span class="mono">%.3f</span> against <span class="mono">%.3f</span>), so on the headline metric alone it wins.
It gets there partly by calling healthy eyes mild: <span class="mono">%d</span> of the <span class="mono">%s</span> healthy test photos (%.1f%%), against <span class="mono">%d</span> (%.1f%%) for tiled MIL.
Its Grade 1 precision is <span class="mono">%.3f</span>, so fewer than a third of its mild calls are right. Tiled MIL wins on accuracy, macro-F1, QWK and Grade 1 precision.</p><p style="margin:.6rem 0 0">
Mild-recall is also a noisy target: there are only <span class="mono">%d</span> mild test photos, so one photo moves it by %.2f points, and tiled MIL's validation Grade 1 recall swung between <span class="mono">%.2f</span> and <span class="mono">%.2f</span> from epoch to epoch.
One training run per model, one seed.</p></div>""" % (
        base["g1_recall"], mil["g1_recall"], fa_b, "{:,}".format(h0), 100 * fa_b / h0, fa_m, 100 * fa_m / h0,
        base["g1_precision"], int(cm_m[1].sum()), 100 / cm_m[1].sum(), lo, hi))

    ui.render('<h2 class="dr-h2">Where the errors go</h2>')
    ui.render('<p class="dr-sub">Rows are the true grade, columns what the model said. The amber frame is the mild row. Hover a cell for the count.</p>')
    mode = st.radio("Show", ["Counts", "% of each true grade"], horizontal=True, label_visibility="collapsed", key="cm_mode")
    mode_key = "Counts" if mode == "Counts" else "pct"
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        ui.render('<div class="dr-h3" style="color:%s">%s</div>' % (theme.PERI, data.MODELS["base"]["long"]))
        st.plotly_chart(confusion_figure("base", mode_key), use_container_width=True, config={"displayModeBar": False}, key="cm_base")
    with c2:
        ui.render('<div class="dr-h3" style="color:%s">%s</div>' % (theme.TEAL, data.MODELS["mil"]["long"]))
        st.plotly_chart(confusion_figure("mil", mode_key), use_container_width=True, config={"displayModeBar": False}, key="cm_mil")
    ui.render("""<p class="dr-small">Most tiled-MIL mistakes sit next to the diagonal. The largest is moderate (2) read as mild (1): <span class="mono">%d</span> photos.
Graders also disagree most between neighbouring stages.</p>""" % cm_m[2, 1])

    ui.render('<h3 class="dr-h3" style="margin-top:1.4rem">Recall for each grade</h3>')
    st.plotly_chart(recall_figure(), use_container_width=True, config={"displayModeBar": False}, key="recall")

    ui.render('<h2 class="dr-h2">Training curves</h2>')
    ui.render('<p class="dr-sub">Per-epoch scores on the validation split (1,082 photos). The amber ring marks the epoch whose weights were kept for testing. '
              'The selection rule is known to be unstable and is on the to-do list.</p>')
    choice = st.selectbox("Metric", list(METRIC_CHOICES), index=0, key="curve_metric")
    col, ylab = METRIC_CHOICES[choice]
    st.plotly_chart(curve_figure(col, ylab), use_container_width=True, config={"displayModeBar": False}, key="curves")
    ui.render('<p class="dr-small">Epochs kept: baseline %d, tiled MIL %d. Tiled MIL trained for %d epochs (about %.0f minutes each on the cloud GPU), the baseline for %d epochs (about %.0f minutes each).</p>' % (
        data.selected_epoch("base"), data.selected_epoch("mil"), len(hist), hist["minutes"].mean(), len(data.history("base")), data.history("base")["minutes"].mean()))

    ui.render('<h2 class="dr-h2">Lesion detection</h2>')
    ui.render('<p class="dr-sub">The second head scores seven lesion types per photo. AUC on the test set; higher is better. Tiled MIL is ahead on microaneurysm, the lesion that defines Grade 1.</p>')
    st.plotly_chart(lesion_figure(), use_container_width=True, config={"displayModeBar": False}, key="lesions")

    explorer()
    external()

    with st.expander("What is QWK?"):
        ui.render("""<div class="dr-prose"><p><b>Quadratic weighted kappa</b> measures how well the model agrees with the human graders, on a scale where 1 is perfect agreement and 0 is no better than chance.</p>
<p>Plain accuracy treats every mistake alike. QWK does not: calling a Grade 2 eye Grade 1 is a small slip, calling it Grade 4 is a big one, and the penalty grows with the square of the distance.
That suits retinopathy, where the grades are ordered. A model can have modest accuracy and still a high QWK if nearly all its errors are one step off.</p>
<p>Here QWK is <span class="mono">%.3f</span> for tiled MIL and <span class="mono">%.3f</span> for the baseline.</p></div>""" % (mil["qwk"], base["qwk"]))


def explorer():
    ui.render('<h2 class="dr-h2">Browse real predictions</h2>')
    ui.render('<p class="dr-sub">Actual output of both models on individual held-out test photos, read from the saved <span class="mono">predictions.csv</span> files. '
              'The photographs themselves are not on this machine, so only the probabilities are shown.</p>')
    pm, pb = data.predictions("mil"), data.predictions("base")
    df = pm.merge(pb, on=["image_id", "grade"], suffixes=("_m", "_b"))
    c1, c2, c3 = st.columns([1, 1.2, 1.4], gap="medium")
    with c1:
        g = st.selectbox("True grade", ["any"] + [str(i) for i in range(5)], index=2, key="ex_grade")
    with c2:
        only = st.selectbox("Show", ["all photos", "models disagree", "tiled MIL wrong", "baseline wrong"], key="ex_filter")
    sub = df if g == "any" else df[df["grade"] == int(g)]
    if only == "models disagree":
        sub = sub[sub["pred_m"] != sub["pred_b"]]
    elif only == "tiled MIL wrong":
        sub = sub[sub["pred_m"] != sub["grade"]]
    elif only == "baseline wrong":
        sub = sub[sub["pred_b"] != sub["grade"]]
    sub = sub.reset_index(drop=True)
    if sub.empty:
        ui.render('<div class="dr-callout">No photos match that filter.</div>')
        return
    with c3:
        idx = st.slider("Photo", 1, len(sub), 1, key="ex_idx", help="%d photos match" % len(sub)) if len(sub) > 1 else 1
    r = sub.iloc[idx - 1]

    def block(sfx, key):
        p = [r["p%d%s" % (k, sfx)] for k in range(5)]
        pred = int(r["pred" + sfx])
        ok = pred == int(r["grade"])
        verdict = ('<span class="dr-pill done">correct</span>' if ok else '<span class="dr-pill open">wrong</span>')
        labels = list(theme.GRADE_SHORT)
        return ('<div class="dr-card flat"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.5rem">'
                '<span class="dr-h3" style="margin:0;color:%s">%s</span>%s</div>%s</div>'
                % (theme.TEAL if key == "mil" else theme.PERI, data.MODELS[key]["long"], verdict,
                   ui.prob_rows(labels, p, theme.GRADE_COLORS)))

    ui.render("""<p class="dr-small" style="margin:.2rem 0 .5rem">Photo <span class="mono">%s</span>, true grade <span class="mono">%s</span>. %d of %d matching photos.</p>
<div class="dr-grid c2">%s%s</div>""" % (r["image_id"], theme.GRADE_SHORT[int(r["grade"])], idx, len(sub),
                                         block("_b", "base"), block("_m", "mil")))


def external():
    d = data.ddr_baseline()
    if not d:
        return
    ui.render('<h2 class="dr-h2">Does it travel to another hospital?</h2>')
    ui.render("""<div class="dr-grid c2" style="align-items:center"><div class="dr-prose"><p>Only the baseline has been run on DDR, a dataset from different hospitals and graders.
Accuracy falls to <span class="mono">%.3f</span> and Grade 1 recall to <span class="mono">%.3f</span> (QWK <span class="mono">%.3f</span>, %s photos),
mostly Grade 2 photos called Grade 1, because the graders there draw the line differently.</p>
<p><b>The tiled model has not been evaluated on DDR yet</b>, so no claim about its external performance is made here.</p></div>
<div class="dr-grid c3">%s%s%s</div></div>""" % (
        d["accuracy"], d["g1_recall"], d["qwk"], "{:,}".format(d["n"]),
        ui.readout("%.3f" % d["accuracy"], "baseline accuracy, DDR"), ui.readout("%.3f" % d["g1_recall"], "baseline Grade 1 recall, DDR", "hot"),
        ui.readout("%.3f" % d["qwk"], "baseline QWK, DDR")))
