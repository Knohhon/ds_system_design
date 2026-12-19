import argparse
import hashlib
import json
import pickle
import tarfile
from io import BytesIO
from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image

from ds_project.data.config import load_config
from ds_project.data.ingest import verify_archive

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
BATCH_SIZE = 10_000


class Annotation(TypedDict):
    image_id: str
    file_name: str
    label: int
    label_name: str
    sha256: str


def convert_batch(
    data: np.ndarray[tuple[int, int], np.dtype[np.uint8]],
    labels: list[int],
    split: str,
    offset: int,
    output: Path,
) -> list[Annotation]:
    images = data.reshape(BATCH_SIZE, 3, 32, 32).transpose(0, 2, 3, 1)
    records: list[Annotation] = []
    for index, (pixels, label) in enumerate(zip(images, labels, strict=True), start=offset):
        image_id = f"{split}_{index:05d}"
        file_name = f"images/{image_id}.png"
        with BytesIO() as buffer:
            Image.fromarray(pixels).save(buffer, format="PNG")
            png = buffer.getvalue()
        (output / file_name).write_bytes(png)
        records.append(
            Annotation(
                image_id=image_id,
                file_name=file_name,
                label=label,
                label_name=CLASSES[label],
                sha256=hashlib.sha256(png).hexdigest(),
            )
        )
    return records


def convert(archive: Path, output: Path) -> None:
    batches = {
        f"cifar-10-batches-py/data_batch_{i + 1}": ("train", i * BATCH_SIZE) for i in range(5)
    }
    batches["cifar-10-batches-py/test_batch"] = ("test", 0)
    records: dict[str, list[Annotation]] = {"train": [], "test": []}

    with archive.open("rb") as stream:
        verify_archive(stream)
        (output / "images").mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                if member.name not in batches or not member.isfile():
                    continue
                split, offset = batches.pop(member.name)
                source = tar.extractfile(member)
                if source is None:
                    raise ValueError(f"Cannot read {member.name}")
                with source:
                    batch = pickle.load(source, encoding="bytes")
                records[split].extend(
                    convert_batch(batch[b"data"], batch[b"labels"], split, offset, output)
                )
    if batches:
        raise ValueError(f"Missing CIFAR-10 batches: {sorted(batches)}")

    annotations = output / "annotations"
    annotations.mkdir(exist_ok=True)
    for split, images in records.items():
        images.sort(key=lambda item: item["image_id"])
        document = {"classes": CLASSES, "images": images}
        (annotations / f"{split}.json").write_text(
            json.dumps(document, indent=2) + "\n", encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CIFAR-10 to PNG and JSON")
    parser.add_argument("--config", type=Path, default=Path("configs/data.json"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--interim-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    archive = args.archive or Path(config.raw_dir) / Path(config.raw_key).name
    output = (args.interim_dir or Path(config.interim_dir)) / config.dataset
    convert(archive, output)
    print(f"Converted {archive} -> {output}")


if __name__ == "__main__":
    main()
