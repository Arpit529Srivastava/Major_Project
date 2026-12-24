"""Image helpers: synthetic placeholder retinas, border crop, tile grid and attention overlays.

Everything here is plain numpy / Pillow so the app starts without torch.
The synthetic retinas are drawn procedurally. They are NOT patient images and exist only to
demonstrate the layout of the result panel when no trained checkpoint is available.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import theme

BORDER_THRESHOLD = 10          # same grey-level cut-off as src/data/preprocess.py
RETINA_SIZE = 1536             # configs/base.yaml: data.retina_size
TILE = 384                     # configs/mil.yaml: tiles.size (stride = size)
MIN_RETINA_FRACTION = 0.25     # configs/mil.yaml: tiles.min_retina_fraction
MAX_TILES = 16                 # configs/mil.yaml: tiles.max_tiles


def crop_retina(img, size):
    """Mirror of src.data.preprocess.crop_retina: trim the black border, pad to square, resize."""
    img = img.convert("RGB")
    grey = np.asarray(img.convert("L"))
    mask = grey > BORDER_THRESHOLD
    if mask.sum() > 0.05 * mask.size:
        ys, xs = np.where(mask)
        img = img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    w, h = img.size
    side = max(w, h)
    square = Image.new("RGB", (side, side), (0, 0, 0))
    square.paste(img, ((side - w) // 2, (side - h) // 2))
    return square.resize((size, size), Image.BICUBIC)


def tile_grid(size, tile, stride):
    """Mirror of src.data.tiling.tile_grid."""
    starts = list(range(0, max(size - tile, 0) + 1, stride))
    if starts[-1] + tile < size:
        starts.append(size - tile)
    return [(y, x) for y in starts for x in starts]


def kept_tiles(img, tile_frac=TILE / RETINA_SIZE, min_frac=MIN_RETINA_FRACTION, max_tiles=MAX_TILES):
    """Tiles (y, x, side, retina_fraction) that the model would receive for a square cropped image."""
    size = img.size[0]
    tile = int(round(size * tile_frac))
    mask = np.asarray(img.convert("L")) > BORDER_THRESHOLD
    coords = tile_grid(size, tile, tile)
    fracs = [float(mask[y:y + tile, x:x + tile].mean()) for y, x in coords]
    keep = [(c, f) for c, f in zip(coords, fracs) if f >= min_frac]
    if not keep:
        keep = [(coords[int(np.argmax(fracs))], max(fracs))]
    if len(keep) > max_tiles:
        idx = np.linspace(0, len(keep) - 1, max_tiles).round().astype(int)
        keep = [keep[i] for i in sorted(set(idx.tolist()))]
    return [(y, x, tile, f) for (y, x), f in keep]


# ---------------------------------------------------------------- synthetic retina

def _blob(layer, cx, cy, r, color, soft=1.0):
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)


def synthetic_fundus(size=768, seed=1, microaneurysms=0, exudates=0, haemorrhages=0, neovessels=0,
                     focus=((0.30, 0.62),)):
    """Draw a stylised fundus photo. Lesions are placed around the given fractional focus points."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    cx = cy = 0.5
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    t = np.clip(r / 0.46, 0, 1)
    base = np.stack([
        215 - 95 * t ** 1.6,
        100 - 62 * t ** 1.4,
        48 - 32 * t ** 1.2,
    ], axis=-1)
    # low-frequency mottling
    noise = Image.fromarray(rng.randint(0, 255, (24, 24), dtype=np.uint8)).resize((size, size), Image.BICUBIC)
    noise = (np.asarray(noise, np.float32) / 255 - 0.5)[..., None] * 26
    base = base + noise * np.array([1.0, 0.7, 0.4])
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))

    # macula (darker, slightly left of centre) and optic disc (bright, right of centre)
    layer = Image.new("RGB", (size, size), (0, 0, 0))
    mac = Image.new("L", (size, size), 0)
    _blob(mac, 0.42 * size, 0.52 * size, 0.055 * size, 255)
    mac = mac.filter(ImageFilter.GaussianBlur(size * 0.03))
    img = Image.composite(Image.new("RGB", (size, size), (120, 40, 18)), img, mac.point(lambda v: int(v * 0.55)))
    disc = Image.new("L", (size, size), 0)
    dcx, dcy = 0.66 * size, 0.46 * size
    _blob(disc, dcx, dcy, 0.05 * size, 255)
    disc = disc.filter(ImageFilter.GaussianBlur(size * 0.008))
    img = Image.composite(Image.new("RGB", (size, size), (246, 214, 140)), img, disc)

    # vessels: arcades leaving the disc, thinning as they branch
    vessels = Image.new("L", (size, size), 0)
    vd = ImageDraw.Draw(vessels)

    def branch(x, y, ang, width, length, depth):
        pts = [(x, y)]
        for _ in range(int(length)):
            ang += rng.normal(0, 0.07)
            x += np.cos(ang) * 4.0
            y += np.sin(ang) * 4.0
            pts.append((x, y))
        for a, b in zip(pts[:-1], pts[1:]):
            vd.line([a, b], fill=255, width=max(1, int(width)))
        if depth > 0 and width > 1.2:
            k = rng.randint(len(pts) // 3, 2 * len(pts) // 3)
            branch(pts[k][0], pts[k][1], ang + rng.choice([-1, 1]) * rng.uniform(0.5, 0.9),
                   width * 0.62, length * 0.6, depth - 1)
            branch(pts[-1][0], pts[-1][1], ang + rng.normal(0, 0.3), width * 0.7, length * 0.45, depth - 1)

    w0 = size * 0.0095
    for base_ang in (np.pi * 0.85, np.pi * 1.15, np.pi * 0.62, np.pi * 1.38, np.pi * 0.98):
        branch(dcx, dcy, base_ang + rng.normal(0, 0.06), w0, size * 0.085, 3)
    vessels = vessels.filter(ImageFilter.GaussianBlur(0.9))
    img = Image.composite(Image.new("RGB", (size, size), (118, 22, 14)), img, vessels.point(lambda v: int(v * 0.85)))

    # lesions
    les = ImageDraw.Draw(img, "RGBA")
    pts = np.array(focus, dtype=np.float32)
    pri = max(1.0, size / 768)

    def scatter(n, spread):
        for _ in range(int(n)):
            f = pts[rng.randint(len(pts))]
            x = np.clip(rng.normal(f[0], spread), 0.12, 0.88) * size
            y = np.clip(rng.normal(f[1], spread), 0.12, 0.88) * size
            yield x, y

    for x, y in scatter(microaneurysms, 0.07):
        rr = rng.uniform(2.0, 3.2) * pri
        les.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(120, 8, 8, 235))
    for x, y in scatter(haemorrhages, 0.06):
        rr = rng.uniform(4, 9) * pri
        les.ellipse([x - rr, y - rr * 0.8, x + rr, y + rr * 0.8], fill=(95, 8, 10, 215))
    for x, y in scatter(exudates, 0.06):
        rr = rng.uniform(2.5, 5.5) * pri
        les.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(246, 226, 140, 235))
    for x, y in scatter(neovessels, 0.05):
        for _ in range(7):
            ang = rng.uniform(0, 2 * np.pi)
            le = rng.uniform(14, 34) * pri
            les.line([x, y, x + np.cos(ang) * le, y + np.sin(ang) * le], fill=(140, 14, 14, 230), width=max(1, int(2 * pri)))

    # circular field of view, soft edge, black border
    fov = Image.new("L", (size, size), 0)
    ImageDraw.Draw(fov).ellipse([size * 0.04, size * 0.04, size * 0.96, size * 0.96], fill=255)
    fov = fov.filter(ImageFilter.GaussianBlur(size * 0.004))
    arr = np.asarray(img, np.float32)
    arr += rng.normal(0, 3.0, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return Image.composite(img, Image.new("RGB", (size, size), (0, 0, 0)), fov)


# ---------------------------------------------------------------- attention overlays

def hot(v):
    """Black -> red -> amber -> white scale (same family as src.xai.heatmaps.colormap)."""
    v = np.clip(v, 0, 1)[..., None]
    return (np.concatenate([np.clip(3 * v, 0, 1), np.clip(3 * v - 1, 0, 1), np.clip(3 * v - 2, 0, 1)], -1) * 255).astype(np.uint8)


def attention_heat(size, tiles, weights):
    """Paint per-tile weights back onto the image plane (average where tiles overlap)."""
    heat = np.zeros((size, size), np.float32)
    cover = np.zeros((size, size), np.float32)
    for (y, x, t, _), w in zip(tiles, weights):
        heat[y:y + t, x:x + t] += w
        cover[y:y + t, x:x + t] += 1
    return np.where(cover > 0, heat / np.maximum(cover, 1), 0)


def overlay(img, heat, alpha=0.55):
    """Min-max scale inside the retina, blur, blend. Same recipe as src/xai/heatmaps.py."""
    retina = np.asarray(img.convert("L")) > BORDER_THRESHOLD
    inside = heat[retina & (heat > 0)]
    lo, hi = (inside.min(), inside.max()) if inside.size else (0.0, 1.0)
    h = np.clip((heat - lo) / max(hi - lo, 1e-8), 0, 1)
    h_img = Image.fromarray((h * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=heat.shape[0] // 14))
    h = np.asarray(h_img, np.float32) / 255 * retina
    col = hot(h)
    base = np.asarray(img.convert("RGB"), np.float32)
    w = (alpha * h)[..., None]
    return Image.fromarray((base * (1 - w) + col * w).astype(np.uint8))


def _font(px):
    for name in ("Menlo.ttc", "SFNSMono.ttf", "DejaVuSansMono.ttf", "Courier New.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_tile_grid(img, tiles, weights=None, top_k=3, label=True):
    """Outline every kept tile; when weights are given, ring the top-k and print their weights."""
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out, "RGBA")
    s = out.size[0]
    teal = tuple(int(theme.TEAL[i:i + 2], 16) for i in (1, 3, 5))
    amber = tuple(int(theme.AMBER[i:i + 2], 16) for i in (1, 3, 5))
    lw = max(1, s // 500)
    for y, x, t, _ in tiles:
        d.rectangle([x, y, x + t - 1, y + t - 1], outline=teal + (150,), width=lw)
    if weights is not None:
        order = np.argsort(weights)[::-1][:top_k]
        f = _font(max(11, s // 48))
        for rank, i in enumerate(order):
            y, x, t, _ = tiles[i]
            d.rectangle([x + lw, y + lw, x + t - 1 - lw, y + t - 1 - lw], outline=amber + (255,), width=lw * 3)
            if label:
                txt = "%.0f%%" % (100 * weights[i])
                d.rectangle([x + 2 * lw, y + 2 * lw, x + 2 * lw + len(txt) * s // 70 + 10, y + 2 * lw + s // 36],
                            fill=(6, 10, 17, 215))
                d.text((x + 2 * lw + 5, y + 2 * lw + 2), txt, fill=amber + (255,), font=f)
    return out


def to_data_uri(img, fmt="JPEG", quality=88):
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.convert("RGB").save(buf, "JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, "PNG")
        mime = "image/png"
    return "data:%s;base64,%s" % (mime, base64.b64encode(buf.getvalue()).decode())
