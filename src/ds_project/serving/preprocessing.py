import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

type Tensor = np.ndarray[tuple[int, ...], np.dtype[np.float32]]


def normalize(
    pixels: np.ndarray[tuple[int, ...], np.dtype[np.uint8]], mean: Tensor, std: Tensor
) -> Tensor:
    values = pixels.astype(np.float32)
    values /= 255
    values -= mean
    values /= std
    return values.transpose(0, 3, 1, 2)


def metadata(directory: Path) -> tuple[Tensor, Tensor, list[str]]:
    stats = json.loads((directory / "stats.json").read_bytes())
    classes = json.loads((directory / "classes.json").read_bytes())
    return parse_metadata(stats, classes)


def parse_metadata(
    stats: dict[str, list[float]], classes: list[str]
) -> tuple[Tensor, Tensor, list[str]]:
    if not all(
        isinstance(stats[key], list) and all(type(value) in (float, int) for value in stats[key])
        for key in ("mean", "std")
    ):
        raise ValueError("Expected numeric RGB statistics")
    mean, std = (np.asarray(stats[key], dtype=np.float32) for key in ("mean", "std"))
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in (mean, std)) or (std <= 0).any():
        raise ValueError("Expected finite RGB mean and positive standard deviations")
    if (
        not isinstance(classes, list)
        or not classes
        or not all(isinstance(name, str) and name.strip() for name in classes)
        or len(set(classes)) != len(classes)
    ):
        raise ValueError("Invalid class names")
    return mean, std, classes


def preprocess(data: bytes, mean: Tensor, std: Tensor) -> Tensor:
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
        rgb = image.convert("RGB")
        if rgb.size != (32, 32):
            rgb = rgb.resize((32, 32), Image.Resampling.BILINEAR)
        return normalize(np.asarray(rgb)[None], mean, std)
