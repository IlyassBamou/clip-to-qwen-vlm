"""Download and cache a few public COCO val2017 images (CC BY 4.0) used across the notebooks."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

COCO = "http://images.cocodataset.org/val2017/{:012d}.jpg"
SAMPLES = {
    "cats_on_couch": 39769,
    "skatepark": 87038,
    "chef_kitchen": 397133,
    "home_kitchen": 37777,
    "sidewalk": 252219,
    "bicycle_street": 174482,
}
CACHE = Path(__file__).resolve().parents[2] / "data" / "images"


def load(name: str) -> Image.Image:
    """Return a sample image by name, downloading it once into data/images/."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.jpg"
    if not path.exists():
        r = requests.get(COCO.format(SAMPLES[name]), timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
    return Image.open(BytesIO(path.read_bytes())).convert("RGB")


def load_all() -> dict[str, Image.Image]:
    return {k: load(k) for k in SAMPLES}
