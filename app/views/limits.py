from __future__ import annotations

from lib import data, ui

LIMITS = [
    ("Single seed, single run", "Each model was trained once with seed 42. Differences of a few points could change with another seed, and no confidence intervals are reported yet.", "open"),
    ("Image-level splits", "Train, validation and test are split by image, not by patient, so photos of the same patient may sit on both sides. 69 near-copies were removed by image fingerprint, which is weaker than a patient-level split.", "open"),
    ("No external validation for tiled MIL", "The tiled model has only been tested on the MMRDR test split. DDR, APTOS and Messidor-2 are pending. The baseline alone falls to %.3f accuracy on DDR.", "open"),
    ("Heatmaps are not scored", "The attention maps have never been compared with expert lesion masks, so they are a visual aid, not evidence.", "open"),
    ("Mild-case precision is modest", "Grade 1 precision is %.3f for tiled MIL: about half of the photos it calls mild are not. Recall is %.3f.", "open"),
    ("Unstable checkpoint selection", "Validation Grade 1 recall moves a lot between epochs, so the kept checkpoint depends on the selection rule. Fixing it is the first item on the to-do list.", "open"),
    ("Other baselines not retrained", "Only the ConvNeXt-Tiny baseline and the tiled model have results so far. ResNet-50, Swin-Tiny and the dual-resolution reproduction are still to run.", "open"),
    ("This app has no model attached", "On this machine there is no checkpoint and no GPU, so the Try it tab runs in demo mode with clearly marked sample outputs.", "open"),
]

ROAD = [
    ("Frozen MMRDR split, duplicate removal, two training runs, first test results", "done", "Done"),
    ("Baseline checked on DDR; cloud demo scripts rehearsed", "done", "Done"),
    ("Web app prototype with demo mode (this app)", "done", "Done"),
    ("Fix the checkpoint-selection rule and retrain", "next", "Next"),
    ("Retrain the other baselines", "next", "Next"),
    ("Run the tiled model on DDR, APTOS and Messidor-2", "next", "Next"),
    ("Score heatmaps against DDR lesion masks (pointing game, IoU)", "plan", "Planned"),
    ("Attach the trained checkpoint to this app for live grading", "plan", "Planned"),
]


def render():
    ddr = data.ddr_baseline()
    mil = data.headline("mil")
    ui.render('<h2 class="dr-h2" style="margin-top:.4rem!important">What this work does not show yet</h2>')
    ui.render('<p class="dr-sub">The first results are encouraging, but they come from one dataset and one run. These are the gaps, stated plainly.</p>')
    rows = []
    for t, d, tone in LIMITS:
        if "%.3f" in d:
            d = d % ((ddr["accuracy"],) if ddr and "falls" in d else (mil["g1_precision"], mil["g1_recall"]))
        rows.append('<div class="dr-row"><span><b>%s</b><span class="d">%s</span></span><span class="dr-pill %s">open</span></div>' % (ui.esc(t), ui.esc(d), tone))
    ui.render('<div class="dr-card flat">%s</div>' % "".join(rows))

    ui.render('<h2 class="dr-h2">Roadmap</h2>')
    ui.render('<p class="dr-sub">From the project plan and the status notes in the repository.</p>')
    ui.render('<div class="dr-card flat">%s</div>' % "".join(
        '<div class="dr-row"><span><span class="d" style="color:var(--bone)">%s</span></span><span class="dr-pill %s">%s</span></div>' % (ui.esc(t), c, l) for t, c, l in ROAD))
    ui.render("""<div class="dr-notice" style="margin-top:1.6rem">%s<div><b>Not for clinical use.</b> Even with every item above completed, this would remain a research tool. Clinical use would need prospective validation,
regulatory clearance and clinician oversight.</div></div>""" % ui.WARN)
