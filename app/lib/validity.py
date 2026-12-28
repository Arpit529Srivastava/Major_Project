"""Heuristic check that an upload looks like a colour fundus photograph.

This is a cheap gate, not a classifier: it looks for the black border around a roughly circular
field of view and for the red-orange colour balance of a retina. It will reject most holiday
photos, screenshots and greyscale scans, and it can still be fooled.

Thresholds were set on the 8,824 MMRDR train+val photos and checked on the 2,225 test photos:
about 99% of real retina photos pass. The non-retina side is weaker: it was checked only on 125
desktop pictures and screenshots. 10 passed, all screenshots of this website.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

BORDER = 10
# inside the retina: red / green and red / blue
MIN_RG, MIN_RB = 1.0, 1.2
# stricter colour needed when the retina fills the whole frame and there is no outline to judge
FULL_RG, FULL_RB = 1.45, 2.0


def check_fundus(img):
    """Return {"ok": bool, "checks": [{name, status, detail}], "reason": str}.

    status is "pass", "warn" (advisory) or "fail" (rejects the image).
    """
    img = img.convert("RGB")
    w, h = img.size
    checks = []

    def add(name, status, detail):
        checks.append({"name": name, "status": status, "detail": detail})

    # 1. resolution: tiles are 384 px cut from a 1536 px retina, so tiny uploads carry no tile detail.
    m = min(w, h)
    if m < 384:
        add("Resolution", "fail", "%d x %d px is smaller than one 384 px tile" % (w, h))
    elif m < 1000:
        add("Resolution", "warn", "%d x %d px; it will be upscaled, so fine lesions may be missed" % (w, h))
    else:
        add("Resolution", "pass", "%d x %d px" % (w, h))

    # work on a bounded copy so big photos stay fast
    scale = 512.0 / max(w, h)
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale)))) if scale < 1 else img
    arr = np.asarray(small, np.float32)
    grey = arr.mean(axis=2)
    mask = grey > BORDER

    px = arr[mask] if mask.any() else arr.reshape(-1, 3)
    r, g, b = (float(px[:, i].mean()) for i in range(3))
    rg, rb = r / max(g, 1.0), r / max(b, 1.0)

    # 2. field of view: a dark surround and a roughly circular bright disc, or a tightly cropped retina
    if mask.mean() < 0.15:
        add("Field of view", "fail", "almost the whole image is black")
        fill = 0.0
    else:
        ys, xs = np.where(mask)
        bbox = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
        fill = float(mask.sum() / bbox)
        aspect = (xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)
        if 0.60 <= fill <= 0.96 and 0.7 <= aspect <= 1.4:
            add("Field of view", "pass", "circular retina with dark border (fill %.2f)" % fill)
        elif fill > 0.96 and 0.7 <= aspect <= 1.6 and rg >= FULL_RG and rb >= FULL_RB:
            add("Field of view", "warn", "no dark border; accepted on colour alone")
        elif fill > 0.96:
            add("Field of view", "fail", "no dark border or circular outline found (fill %.2f)" % fill)
        else:
            add("Field of view", "fail", "bright region is not a single disc (fill %.2f, aspect %.2f)" % (fill, aspect))

    # 3. colour balance inside the retina: red > green > blue
    if rg >= MIN_RG and rb >= MIN_RB and r > g > b:
        add("Colour balance", "pass", "red-orange dominant (R/G %.2f)" % rg)
    else:
        add("Colour balance", "fail", "not the red-orange tone of a retina (R/G %.2f)" % rg)

    # 4. advisory: exposure and sharpness
    lum = float(grey[mask].mean()) if mask.any() else float(grey.mean())
    if lum < 35 or lum > 215:
        add("Exposure", "warn", "mean brightness %.0f/255 is very %s" % (lum, "dark" if lum < 35 else "bright"))
    else:
        add("Exposure", "pass", "mean brightness %.0f/255" % lum)
    gy = np.abs(np.diff(grey, axis=0))[:, :-1]
    gx = np.abs(np.diff(grey, axis=1))[:-1, :]
    inner = (mask[:-1, :-1] & mask[1:, 1:])
    sharp = float((gx + gy)[inner].mean()) if inner.any() else 0.0
    if sharp < 0.8:
        add("Sharpness", "warn", "image looks very smooth (edge strength %.2f); it may be blurred or out of focus" % sharp)
    else:
        add("Sharpness", "pass", "edge strength %.2f" % sharp)

    failed = [c for c in checks if c["status"] == "fail"]
    reason = "; ".join("%s: %s" % (c["name"], c["detail"]) for c in failed)
    return {"ok": not failed, "checks": checks, "reason": reason}
