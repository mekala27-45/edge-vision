from __future__ import annotations

import numpy as np
from PIL import Image

from edgevision.preprocess import IMAGENET_MEAN, IMAGENET_STD, SIZE, preprocess


def test_shape_dtype_contiguous() -> None:
    out = preprocess(Image.new("RGB", (500, 300), (128, 128, 128)))
    assert out.shape == (1, 3, SIZE, SIZE)
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"]


def test_black_image_normalization() -> None:
    out = preprocess(Image.new("RGB", (224, 224), (0, 0, 0)))
    expected = -IMAGENET_MEAN / IMAGENET_STD  # pixel 0 -> (0 - mean)/std
    for c in range(3):
        assert np.allclose(out[0, c], expected[c], atol=1e-5)


def test_grayscale_is_converted_to_rgb() -> None:
    out = preprocess(Image.new("L", (224, 224), 255))
    expected = (1.0 - IMAGENET_MEAN) / IMAGENET_STD  # white -> (1 - mean)/std
    for c in range(3):
        assert np.allclose(out[0, c], expected[c], atol=1e-5)
