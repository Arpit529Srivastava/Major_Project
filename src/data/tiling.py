"""Cut a square retina image into tiles and keep the ones that are mostly retina."""
import numpy as np
import torch


def tile_grid(size, tile, stride):
    """Top-left corners of a regular grid that covers a size x size image."""
    starts = list(range(0, max(size - tile, 0) + 1, stride))
    if starts[-1] + tile < size:  # make sure the right and bottom edges are covered
        starts.append(size - tile)
    return [(y, x) for y in starts for x in starts]


def make_tiles(img_tensor, tile, stride, min_retina_fraction, max_tiles=None, randomize=False,
               retina_mask=None):
    """Split a normalised image tensor [3, S, S] into tiles.

    retina_mask: bool array [S, S] marking retina pixels (computed before normalisation).
    Returns tiles [N, 3, tile, tile] and coords [N, 2] (top-left y, x) for the kept tiles.
    """
    size = img_tensor.shape[-1]
    coords = tile_grid(size, tile, stride)
    if retina_mask is not None:
        frac = [retina_mask[y:y + tile, x:x + tile].mean() for y, x in coords]
        keep = [c for c, f in zip(coords, frac) if f >= min_retina_fraction]
        if not keep:  # never return an empty bag
            keep = [coords[int(np.argmax(frac))]]
        coords = keep
    if max_tiles is not None and len(coords) > max_tiles:
        if randomize:
            idx = np.random.choice(len(coords), max_tiles, replace=False)
        else:  # evenly spaced, deterministic
            idx = np.linspace(0, len(coords) - 1, max_tiles).round().astype(int)
        coords = [coords[i] for i in sorted(idx)]
    tiles = torch.stack([img_tensor[:, y:y + tile, x:x + tile] for y, x in coords])
    return tiles, torch.tensor(coords, dtype=torch.long)
