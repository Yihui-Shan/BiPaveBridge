from pathlib import Path
from random import randint

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _files(folder: Path):
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS])


def _resize_short_side(img: Image.Image, size: int, interpolation) -> Image.Image:
    w, h = img.size
    scale = size / min(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    return TF.resize(img, [nh, nw], interpolation=interpolation, antialias=True)


def _paired_crop(images, size: int, train: bool):
    w, h = images[0].size
    if train:
        left = randint(0, max(0, w - size))
        top = randint(0, max(0, h - size))
    else:
        left = max(0, (w - size) // 2)
        top = max(0, (h - size) // 2)
    return [TF.crop(im, top, left, size, size) for im in images]


def _to_gray_tensor(img: Image.Image) -> torch.Tensor:
    x = TF.pil_to_tensor(img.convert("L")).float() / 255.0
    return x * 2.0 - 1.0


def _to_mask_tensor(img: Image.Image) -> torch.Tensor:
    x = TF.pil_to_tensor(img.convert("L")).float() / 255.0
    return (x > 0.5).float()


class PairedPavementDataset(Dataset):
    """Expected structure:

    root/
      train|val|test/
        depth/
        intensity/
        mask/          # optional; filenames must match depth/intensity
    """

    def __init__(self, root: str, split: str, image_size: int = 512, require_mask: bool = True):
        self.root = Path(root) / split
        self.depth_dir = self.root / "depth"
        self.intensity_dir = self.root / "intensity"
        self.mask_dir = self.root / "mask"
        self.image_size = image_size
        self.train = split == "train"
        self.require_mask = require_mask

        depth_files = _files(self.depth_dir)
        intensity_map = {p.stem: p for p in _files(self.intensity_dir)}
        mask_map = {p.stem: p for p in _files(self.mask_dir)} if self.mask_dir.exists() else {}

        self.items = []
        for d in depth_files:
            if d.stem not in intensity_map:
                continue
            m = mask_map.get(d.stem)
            if require_mask and m is None:
                continue
            self.items.append((d, intensity_map[d.stem], m))

        if not self.items:
            raise RuntimeError(f"No paired samples found under {self.root}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        d_path, i_path, m_path = self.items[idx]
        d = Image.open(d_path).convert("L")
        i = Image.open(i_path).convert("L")
        if m_path is not None:
            m = Image.open(m_path).convert("L")
        else:
            m = Image.new("L", d.size, 0)

        # Preserve aspect ratio, then crop to square with identical geometry.
        d = _resize_short_side(d, self.image_size, InterpolationMode.BILINEAR)
        i = _resize_short_side(i, self.image_size, InterpolationMode.BILINEAR)
        m = _resize_short_side(m, self.image_size, InterpolationMode.NEAREST)
        d, i, m = _paired_crop([d, i, m], self.image_size, self.train)

        return {
            "depth": _to_gray_tensor(d),
            "intensity": _to_gray_tensor(i),
            "mask": _to_mask_tensor(m),
            "name": d_path.stem,
        }
