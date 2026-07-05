"""Fetch real photos for benchmarking (seeded → reproducible)."""

from __future__ import annotations

import io
from pathlib import Path

import requests
from PIL import Image

_TIMEOUT_S = 30


def fetch_seeded_images(
    n: int, size: int = 224, cache_dir: Path | None = None
) -> list[Image.Image]:
    """`n` deterministic real photos from Lorem Picsum (`/seed/...`), cached to disk.

    Seeded URLs return the same image every run, so the fidelity benchmark is
    reproducible while still using genuine photographs.
    """
    images: list[Image.Image] = []
    for i in range(n):
        cached = cache_dir / f"img_{i}.jpg" if cache_dir else None
        if cached is not None and cached.exists():
            images.append(Image.open(cached).convert("RGB"))
            continue
        url = f"https://picsum.photos/seed/edgevision{i}/{size}"
        resp = requests.get(url, timeout=_TIMEOUT_S)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            img.save(cached)
        images.append(img)
    return images
