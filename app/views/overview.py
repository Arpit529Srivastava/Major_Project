from __future__ import annotations

import numpy as np
import streamlit as st
from PIL import Image

from lib import data, fundus, samples, theme, ui

RESIZED = 224          # baseline input side (configs/baseline_convnext_tiny.yaml)


@st.cache_data(show_spinner=False)
def _hero_html():
    s = samples.build("B")
    img, tiles, w = s["image"], s["tiles"], s["weights"]
    size = img.size[0]
    wn = w / w.max()
    rects = []
    order = np.argsort(-w)
    rank = {int(i): r for r, i in enumerate(order)}
    for i, (y, x, t, _) in enumerate(tiles):
        v = float(wn[i]) ** 0.8
        col = tuple(int(c) for c in fundus.hot(np.array([0.18 + 0.5 * v]))[0])
        rects.append('<rect class="t" x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="rgb(%d,%d,%d)" style="--o:%.2f;animation-delay:%.2fs"/>'
                     % (100 * x / size, 100 * y / size, 100 * t / size, 100 * t / size, col[0], col[1], col[2], 0.08 + 0.45 * v, 0.5 + 0.09 * rank[i]))
    rects = ['<defs><clipPath id="eyeclip"><circle cx="50" cy="50" r="48"/></clipPath><filter id="soft" x="-10%" y="-10%" width="120%" height="120%"><feGaussianBlur stdDeviation="4"/></filter></defs>'
             '<g clip-path="url(#eyeclip)"><g filter="url(#soft)">' + "".join(rects) + "</g></g>"]
    lines = "".join('<path class="gl" d="M%d 0V100M0 %d H100"/>' % (v, v) for v in (25, 50, 75))
    # loupe: a real crop of the same synthetic image around the drawn microaneurysms
    cx, cy, half = 0.58, 0.30, 0.055
    crop = img.crop((int((cx - half) * size), int((cy - half) * size), int((cx + half) * size), int((cy + half) * size)))
    crop = crop.resize((260, 260), Image.LANCZOS)
    eye = ui.to_data_uri(img)
    loupe = ui.to_data_uri(crop)
    leader = '<svg class="leader" viewBox="0 0 100 100"><path d="M%.1f %.1f L78 76" stroke="#F2B04A" stroke-width=".35" stroke-dasharray="1.2 1" fill="none"/><circle cx="%.1f" cy="%.1f" r="2.4" fill="none" stroke="#F2B04A" stroke-width=".4"/></svg>' % (cx * 100, cy * 100, cx * 100, cy * 100)
    return ('<div class="dr-scope" role="img" aria-label="Synthetic retina with a 4 by 4 tile grid, attention shading and a magnified view of microaneurysms">'
            '<div class="eye"><img src="%s" alt=""/></div>'
            '<svg class="grid" viewBox="0 0 100 100" preserveAspectRatio="none">%s%s</svg>%s'
            '<div class="dr-loupe"><img src="%s" alt=""/></div>'
            '<div class="dr-loupe-cap">microaneurysms, full detail</div></div>' % (eye, "".join(rects), lines, leader, loupe))


@st.cache_data(show_spinner=False)
def _resize_pair():
    img = samples.build("B")["image"]
    size = img.size[0]
    cx, cy, half = 0.58, 0.30, 0.095
    box = (int((cx - half) * size), int((cy - half) * size), int((cx + half) * size), int((cy + half) * size))
    full = img.crop(box).resize((340, 340), Image.NEAREST)
    small_side = max(8, int(round(size * RESIZED / fundus.RETINA_SIZE)))      # same shrink ratio as 1536 -> 224
    small = img.resize((small_side, small_side), Image.BICUBIC)
    k = small_side / size
    sbox = tuple(int(round(v * k)) for v in box)
    shrunk = small.crop(sbox).resize((340, 340), Image.NEAREST)
    return ui.to_data_uri(full), ui.to_data_uri(shrunk), fundus.RETINA_SIZE / RESIZED


GLYPHS = {
    "photo": '<svg viewBox="0 0 120 72"><rect x="6" y="5" width="108" height="62" rx="5" fill="#02050a" stroke="#24324A"/>'
             '<circle cx="60" cy="36" r="27" fill="#B5532A"/><circle cx="72" cy="33" r="5" fill="#F4D9A0"/>'
             '<path d="M72 33 52 24M72 33 48 40M72 33 56 52" stroke="#5a170c" stroke-width="1.4" fill="none"/></svg>',
    "crop": '<svg viewBox="0 0 120 72"><rect x="30" y="4" width="64" height="64" fill="#02050a"/>'
            '<circle cx="62" cy="36" r="27" fill="#B5532A"/><circle cx="74" cy="33" r="5" fill="#F4D9A0"/>'
            '<path d="M30 14V4h10M84 4h10v10M94 58v10H84M40 68H30V58" stroke="#2FC4B2" stroke-width="2" fill="none"/></svg>',
    "tiles": '<svg viewBox="0 0 120 72"><g transform="translate(28 4)"><rect width="64" height="64" fill="#02050a"/>'
             '<circle cx="32" cy="32" r="29" fill="#B5532A"/>'
             '<path d="M16 0V64M32 0V64M48 0V64M0 16H64M0 32H64M0 48H64" stroke="#2FC4B2" stroke-width="1"/>'
             '<rect x="0" y="0" width="16" height="16" fill="#02050a" opacity=".8"/><rect x="48" y="0" width="16" height="16" fill="#02050a" opacity=".8"/>'
             '<rect x="0" y="48" width="16" height="16" fill="#02050a" opacity=".8"/><rect x="48" y="48" width="16" height="16" fill="#02050a" opacity=".8"/>'
             '<rect x="32" y="16" width="16" height="16" fill="none" stroke="#F2B04A" stroke-width="2"/></g></svg>',
    "enc": '<svg viewBox="0 0 120 72"><g fill="#B5532A" stroke="#2FC4B2"><rect x="6" y="8" width="20" height="20"/><rect x="6" y="26" width="20" height="20"/><rect x="6" y="44" width="20" height="20"/></g>'
           '<path d="M28 18H44M28 36H44M28 54H44" stroke="#56647C"/><rect x="44" y="6" width="38" height="60" rx="6" fill="#0f2a2a" stroke="#2FC4B2"/>'
           '<path d="M52 20H74M52 30H74M52 40H74M52 50H74" stroke="#2FC4B2" stroke-opacity=".6" stroke-width="3" stroke-linecap="round"/>'
           '<path d="M84 18H100M84 36H100M84 54H100" stroke="#56647C"/><g fill="#8F9BE0"><rect x="100" y="12" width="14" height="10" rx="2"/><rect x="100" y="31" width="14" height="10" rx="2"/><rect x="100" y="49" width="14" height="10" rx="2"/></g></svg>',
    "attn": '<svg viewBox="0 0 120 72"><g fill="#F2B04A"><rect x="10" y="44" width="12" height="22" rx="2" opacity=".35"/><rect x="28" y="30" width="12" height="36" rx="2" opacity=".6"/>'
            '<rect x="46" y="6" width="12" height="60" rx="2"/><rect x="64" y="38" width="12" height="28" rx="2" opacity=".45"/><rect x="82" y="50" width="12" height="16" rx="2" opacity=".3"/></g>'
            '<text x="104" y="42" fill="#DCE5F0" font-size="20" font-family="serif">&#931;</text></svg>',
    "out": '<svg viewBox="0 0 120 72"><g><rect x="6" y="8" width="16" height="10" fill="#56B4E9"/><rect x="24" y="8" width="16" height="10" fill="#F0E442"/><rect x="42" y="8" width="16" height="10" fill="#E69F00"/><rect x="60" y="8" width="16" height="10" fill="#D55E00"/><rect x="78" y="8" width="16" height="10" fill="#CC79A7"/></g>'
           '<g fill="#2FC4B2"><circle cx="12" cy="40" r="4"/><circle cx="26" cy="40" r="4"/><circle cx="40" cy="40" r="4"/><circle cx="54" cy="40" r="4" opacity=".4"/><circle cx="68" cy="40" r="4" opacity=".4"/><circle cx="82" cy="40" r="4" opacity=".4"/><circle cx="96" cy="40" r="4" opacity=".4"/></g>'
           '<g transform="translate(6 52)"><rect width="30" height="16" fill="#02050a"/><circle cx="15" cy="8" r="7" fill="#B5532A"/><circle cx="18" cy="8" r="4" fill="#F2B04A" opacity=".9"/></g></svg>',
}


def pipeline():
    nodes = [
        ("photo", "Fundus photo", "Any size, with the usual black border around the retina.", False),
        ("crop", "Crop the border", 'Trim to the retina, pad to a square, resize to <span class="m">1536 px</span>.', False),
        ("tiles", "Cut into tiles", 'Up to <span class="m">16</span> tiles of <span class="m">384 x 384 px</span>. Mostly-black tiles are dropped.', False),
        ("enc", "Shared ConvNeXt-Tiny", "One encoder with the same weights reads every tile at full detail.", True),
        ("attn", "Gated attention", "Learns one weight per tile, then takes the weighted sum of tile features.", True),
        ("out", "Grade, lesions, heatmap", "A grade from 0 to 4, seven lesion scores, and the tile weights drawn as a map.", False),
    ]
    items = "".join('<div class="dr-node %s">%s<h4>%s</h4><p>%s</p></div>' % ("key" if k else "", GLYPHS[g], t, d) for g, t, d, k in nodes)
    return '<div class="dr-pipe" role="list">%s</div>' % items


def method():
    full_uri, small_uri, ratio = _resize_pair()
    ui.render('<h2 class="dr-h2" style="margin-top:.4rem!important">Why the mild stage is the hard one</h2>')
    ui.render("""<div class="dr-grid c2" style="align-items:start">
<div class="dr-prose"><p>Retinopathy is graded from 0 (none) to 4 (proliferative). Grade 1 is called only when a few microaneurysms are present, the earliest and easiest change to miss.</p>
<p>A standard classifier shrinks the whole photo. Going from 1536 to 224 pixels keeps <span class="mono">1/%.1f</span> of the width, so a dot a few pixels wide blurs into the background.
Tiles avoid that: each 384-pixel tile is read at the original sharpness.</p>
<p class="dr-small">The comparison is a synthetic drawing made with the same shrink ratio.</p></div>
<div class="dr-grid c2">%s%s</div></div>"""
              % (ratio,
                 ui.figure(full_uri, "<b>Full detail.</b> Drawn microaneurysms are clear red dots.", alt="Region at full detail"),
                 ui.figure(small_uri, "<b>Shrunk to 224 px.</b> The same region after the baseline's resize.", alt="Same region after shrinking")))
    ui.render('<h2 class="dr-h2">How the model reads a photo</h2>')
    ui.render('<p class="dr-sub">A multiple-instance learning model treats one photo as a bag of tiles. Only the photo has a label; the model decides which tiles carry the evidence.</p>')
    ui.render(pipeline())
    ui.render("""<p class="dr-small">Encoder: ConvNeXt-Tiny (not ResNet), shared across tiles. Pooling: gated attention (Ilse et al., 2018).
The two heads share the pooled feature: a 5-class grade head and a 7-output lesion head
(microaneurysm, hard exudate, intraretinal haemorrhage, VB/IRMA, neovascularisation, vitreous haemorrhage, retinal detachment).</p>""")
    ui.render('<h2 class="dr-h2">Data and protocol</h2>')
    ui.render("""<div class="dr-grid c4">%s%s%s%s</div>
<p class="dr-small" style="margin-top:.8rem">MMRDR is the training and test source. The test split is used once per final model and never for tuning.
The 69 training photos that duplicated test photos were removed, found by image fingerprint and checked by eye.</p>"""
              % (ui.readout("11,118", "fundus photos in MMRDR"),
                 ui.readout("7,742 / 1,082 / 2,225", "train / validation / test"),
                 ui.readout("69", "duplicate photos removed"),
                 ui.readout("Grade 1 recall", "headline metric; QWK is secondary", "hot")))
