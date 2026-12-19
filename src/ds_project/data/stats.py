import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ds_project.data.config import load_config, version_dir


def calculate_stats(dataset: Path) -> dict[str, list[float]]:
    train = dataset / "annotations" / "train.json"
    records = json.loads(train.read_text(encoding="utf-8"))["images"]
    total = np.zeros(3, dtype=np.float64)
    squared_total = np.zeros(3, dtype=np.float64)
    count = 0

    for record in records:
        with Image.open(dataset / record["file_name"]) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
        total += pixels.sum(axis=(0, 1))
        squared_total += np.square(pixels).sum(axis=(0, 1))
        count += pixels.shape[0] * pixels.shape[1]

    if not count:
        raise ValueError(f"No training pixels in {train}")
    mean = total / count
    variance = squared_total / count - np.square(mean)
    std = np.sqrt(np.maximum(variance, 0.0))
    return {"mean": mean.tolist(), "std": std.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute RGB statistics for training pixels in [0, 1]"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/data.json"))
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--version")
    args = parser.parse_args()
    config = load_config(args.config)
    dataset = version_dir(
        (args.processed_dir or Path(config.processed_dir)) / config.dataset,
        args.version if args.version is not None else config.version,
    )
    stats = calculate_stats(dataset)
    output = dataset / "stats.json"
    output.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Saved training statistics to {output}")


if __name__ == "__main__":
    main()
