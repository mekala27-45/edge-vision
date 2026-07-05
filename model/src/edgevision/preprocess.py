"""ImageNet preprocessing — kept deliberately simple so the browser (TypeScript)
side can replicate it exactly: resize to 224x224, scale to [0,1], normalize with
the ImageNet mean/std, and produce a CHW float32 tensor.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image

SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(img: Image.Image) -> NDArray[np.float32]:
    """PIL image -> (1, 3, 224, 224) float32 tensor, ImageNet-normalized."""
    resized = img.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # HWC in [0, 1]
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = arr.transpose(2, 0, 1)[np.newaxis, ...]  # (1, 3, H, W)
    return np.ascontiguousarray(chw, dtype=np.float32)
