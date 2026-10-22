"""PyTorch datasets for the three model families.

Every item is a dict:
  x           : the model input (tensor, or tuple of tensors for the dual-resolution model)
  grade       : long, 0 to 4
  lesions     : float [7] (zeros when the dataset has no lesion labels)
  has_lesions : float, 1 if lesion labels exist
  tile_mask, tile_coords : only for the tiled MIL model
"""
import os
import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from src.data.mmrdr import LESIONS
from src.data.preprocess import BORDER_THRESHOLD, crop_retina
from src.data.tiling import make_tiles, tile_grid

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_retina(row, retina_size):
    """Use the cached crop if it exists, otherwise crop the original on the fly."""
    cache = row.get("cache_path")
    if isinstance(cache, str) and os.path.exists(cache):
        img = Image.open(cache).convert("RGB")
        if img.size != (retina_size, retina_size):
            img = img.resize((retina_size, retina_size), Image.BICUBIC)
        return img
    return crop_retina(Image.open(row["path"]), retina_size)


def augment(img):
    """Same augmentation as the earlier notebooks: flip, rotate 10 deg, colour jitter 0.2."""
    if random.random() < 0.5:
        img = TF.hflip(img)
    img = TF.rotate(img, random.uniform(-10, 10), interpolation=TF.InterpolationMode.BILINEAR)
    img = TF.adjust_brightness(img, random.uniform(0.8, 1.2))
    img = TF.adjust_contrast(img, random.uniform(0.8, 1.2))
    img = TF.adjust_saturation(img, random.uniform(0.8, 1.2))
    return img


def to_tensor(img):
    return TF.normalize(TF.to_tensor(img), MEAN, STD)


class _Base(Dataset):
    def __init__(self, df, retina_size, train):
        self.df = df.reset_index(drop=True)
        self.retina_size = retina_size
        self.train = train

    def __len__(self):
        return len(self.df)

    def _labels(self, row):
        has = int(row.get("has_lesions", 0) or 0)
        lesions = [float(row[c]) for c in LESIONS] if has else [0.0] * len(LESIONS)
        return {"grade": torch.tensor(int(row["grade"]), dtype=torch.long),
                "lesions": torch.tensor(lesions, dtype=torch.float32),
                "has_lesions": torch.tensor(float(has))}

    def _image(self, row):
        img = load_retina(row, self.retina_size)
        return augment(img) if self.train else img


class ResizeDataset(_Base):
    """Whole retina resized to one size (ResNet-50, ConvNeXt-Tiny, Swin-Tiny baselines)."""

    def __init__(self, df, size, train, retina_size=1536):
        super().__init__(df, retina_size, train)
        self.size = size

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Shrink before augmenting: same result at the final size, far less CPU per image.
        img = load_retina(row, self.retina_size).resize((self.size, self.size), Image.BICUBIC)
        if self.train:
            img = augment(img)
        return {"x": to_tensor(img), **self._labels(row)}


class DualResDataset(_Base):
    """Same augmented retina at two sizes (base-paper reproduction)."""

    def __init__(self, df, low_size, high_size, train, retina_size=1536):
        super().__init__(df, retina_size, train)
        self.low, self.high = low_size, high_size

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = self._image(row)
        low = to_tensor(img.resize((self.low, self.low), Image.BICUBIC))
        high = to_tensor(img.resize((self.high, self.high), Image.BICUBIC))
        return {"x": (low, high), **self._labels(row)}


class TiledDataset(_Base):
    """Full-resolution retina cut into tiles (tiled MIL). Bags are padded to a fixed size."""

    def __init__(self, df, retina_size, tile, stride, min_retina_fraction, max_tiles, train):
        super().__init__(df, retina_size, train)
        self.tile, self.stride = tile, stride
        self.min_frac = min_retina_fraction
        self.max_tiles = max_tiles
        self.bag_size = min(max_tiles or 10 ** 9, len(tile_grid(retina_size, tile, stride)))

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = self._image(row)
        retina = np.asarray(img.convert("L")) > BORDER_THRESHOLD
        tiles, coords = make_tiles(to_tensor(img), self.tile, self.stride, self.min_frac,
                                   max_tiles=self.max_tiles, randomize=self.train, retina_mask=retina)
        n = tiles.shape[0]
        pad = self.bag_size - n
        mask = torch.zeros(self.bag_size, dtype=torch.bool)
        mask[:n] = True
        if pad > 0:
            tiles = torch.cat([tiles, tiles.new_zeros(pad, *tiles.shape[1:])])
            coords = torch.cat([coords, coords.new_zeros(pad, 2)])
        return {"x": tiles, "tile_mask": mask, "tile_coords": coords, **self._labels(row)}


def build_dataset(cfg, df, train):
    m, d = cfg["model"], cfg["data"]
    if m["name"] == "tiled_mil":
        t = cfg["tiles"]
        return TiledDataset(df, d["retina_size"], t["size"], t["stride"], t["min_retina_fraction"],
                            t["max_tiles"], train)
    if m["name"] == "dualres_convnext":
        return DualResDataset(df, m["low_size"], m["high_size"], train, d["retina_size"])
    return ResizeDataset(df, m["image_size"], train, d["retina_size"])
