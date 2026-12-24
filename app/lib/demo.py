"""Scripted "demo preview" results for the known photos in demo_photos/.

Nothing here comes from a trained model. A photo is recognised by the SHA-256 of its bytes (so renaming
does not matter) or, failing that, by a filename starting stage<digit>_. The grade and lesion labels are the
photo's true MMRDR labels; the probabilities, attention weights and delay are scripted so a team walkthrough
looks like a real run. Every result built from this module is stamped "Demo preview, scripted result".
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re

import numpy as np

from . import data, theme

DIR = data.ROOT / "demo_photos"
BADGE = "Demo preview, scripted result"
LESION_KEYS = list(theme.LESION_LABELS.keys())
# Used only for the filename fallback, where the manifest labels are not available.
DEFAULT_LESIONS = {
    0: [], 1: ["microaneurysm"], 2: ["microaneurysm", "hard_exudate"],
    3: ["microaneurysm", "hard_exudate", "intraretinal_hemorrhage"],
    4: ["microaneurysm", "hard_exudate", "intraretinal_hemorrhage", "neovascularization"],
}
_cache = {}


def _load():
    if "m" not in _cache:
        entries, by_hash, by_file = [], {}, {}
        mp = DIR / "manifest.json"
        if mp.exists():
            for e in json.loads(mp.read_text()):
                p = DIR / e["file"]
                if not p.exists():
                    continue
                entries.append(e)
                by_file[e["file"]] = e
                by_hash[hashlib.sha256(p.read_bytes()).hexdigest()] = e
        _cache["m"] = (entries, by_hash, by_file)
    return _cache["m"]


def entries():
    return _load()[0]


def listing(per_stage=5):
    """First few photos of each stage (sorted by file name) for the Try it page."""
    out, seen = [], {}
    for e in sorted(entries(), key=lambda x: (x["grade"], x["file"])):
        if seen.get(e["grade"], 0) < per_stage:
            seen[e["grade"]] = seen.get(e["grade"], 0) + 1
            out.append({"file": e["file"], "id": e["id"], "grade": e["grade"], "lesions": e["lesions"]})
    return out


def path_for(file):
    e = _load()[2].get(file)
    return (DIR / e["file"]) if e else None


def thumb_bytes(file, side=240):
    key = ("t", file, side)
    if key not in _cache:
        from PIL import Image

        p = path_for(file)
        if p is None:
            return None
        img = Image.open(p).convert("RGB")
        img.thumbnail((side, side), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        _cache[key] = buf.getvalue()
    return _cache[key]


def identify(raw, filename=None):
    """Return {grade, lesions, id, seed, how} for a recognised demo photo, else None."""
    h = hashlib.sha256(raw).hexdigest()
    e = _load()[1].get(h)
    if e:
        return {"grade": int(e["grade"]), "lesions": list(e["lesions"]), "id": e["id"], "seed": int(h[:8], 16), "how": "hash"}
    m = re.match(r"stage([0-4])_", os.path.basename(filename or ""), re.I)
    if m:
        g = int(m.group(1))
        return {"grade": g, "lesions": DEFAULT_LESIONS[g], "id": os.path.basename(filename), "seed": int(h[:8], 16), "how": "filename"}
    return None


def delay_seconds():
    """Time budget (seconds) for the tile steps. Default 23 to 26.8 s, which makes the whole run
    (press Run to result card) about 28 to 32 s. DEMO_DELAY_SECONDS overrides it; 0 disables the delay."""
    v = os.environ.get("DEMO_DELAY_SECONDS", "").strip()
    if v:
        try:
            return max(0.0, float(v))
        except ValueError:
            pass
    return round(random.uniform(23.0, 26.8), 1)


def scores(info):
    """Deterministic grade and lesion probabilities for a recognised photo."""
    rng = np.random.RandomState(info["seed"] % (2 ** 31))
    g = info["grade"]
    peak = rng.uniform(0.70, 0.90)
    w = np.zeros(5)
    for k in range(5):
        d = abs(k - g)
        if d:
            w[k] = (1.0 if d == 1 else 0.18 if d == 2 else 0.04) * rng.uniform(0.6, 1.4)
    w = w / w.sum() * (1 - peak)
    w[g] = peak
    lesion = []
    for key in LESION_KEYS:
        lesion.append(rng.uniform(0.74, 0.96) if key in info["lesions"] else rng.uniform(0.02, 0.17))
    return w, np.array(lesion)


def weights(tiles, size, info):
    """Attention weights over the real kept tiles: a few small hot tiles for stage 1, broader hot regions above."""
    rng = np.random.RandomState((info["seed"] + 7) % (2 ** 31))
    g = info["grade"]
    n = len(tiles)
    centres = np.array([((x + t / 2) / size, (y + t / 2) / size) for y, x, t, _ in tiles])
    if g == 0:
        w = np.exp(rng.normal(0, 0.22, n))
    else:
        k = {1: 3, 2: 3, 3: 4, 4: 5}[g]
        sigma = {1: 0.06, 2: 0.11, 3: 0.15, 4: 0.19}[g]
        strength = {1: 2.4, 2: 2.8, 3: 3.4, 4: 3.9}[g]
        picks = rng.choice(n, size=min(k, n), replace=False)
        prox = np.zeros(n)
        for p in picks:
            d2 = ((centres - centres[p]) ** 2).sum(1)
            prox = np.maximum(prox, np.exp(-d2 / (2 * sigma ** 2)))
        w = np.exp(strength * prox + rng.normal(0, 0.18, n))
    return w / w.sum()
