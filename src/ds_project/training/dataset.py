from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split  # type: ignore[import-untyped]

from ds_project.data.convert import Annotation
from ds_project.data.s3 import S3Client
from ds_project.serving.preprocessing import normalize

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

SPLITS = ("train", "val", "test")


def cache_dataset(client: S3Client, bucket: str, prefix: str) -> Path:
    prefix = prefix.rstrip("/")
    if not prefix or prefix.startswith("/") or ".." in prefix.split("/"):
        raise ValueError(f"Invalid dataset path: {prefix}")
    directory = Path("data/training-cache") / bucket / prefix
    if (directory / "manifest.json").is_file():
        return directory

    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        staging = Path(tmp)
        (staging / "annotations").mkdir()
        (staging / "images").mkdir()

        def download(name: str, digest: str | None = None) -> None:
            path = staging / name
            if not path.resolve().is_relative_to(staging.resolve()):
                raise ValueError(f"Invalid file path: {name}")
            with BytesIO() as stream:
                client.download_fileobj(bucket, f"{prefix}/{name}", stream)
                data = stream.getvalue()
            if digest is not None and hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")
            path.write_bytes(data)

        download("manifest.json")
        manifest = json.loads((staging / "manifest.json").read_bytes())
        if manifest["version"] != directory.name:
            raise ValueError("Dataset version mismatch")
        for item in manifest["files"]:
            download(item["path"], item["sha256"])

        def download_image(record: Annotation) -> None:
            download(record["file_name"], record["sha256"])

        with ThreadPoolExecutor(max_workers=10) as pool:
            for split in SPLITS:
                records = json.loads((staging / f"annotations/{split}.json").read_bytes())[
                    "images"
                ]
                if len(records) != manifest["splits"][split]:
                    raise ValueError(f"Unexpected size of {split}")
                list(pool.map(download_image, records))
        staging.rename(directory)
    return directory


def make_loaders(
    directory: Path, batch_size: int, seed: int, max_train_samples: int | None
) -> tuple[dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]], list[str]]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    stats = json.loads((directory / "stats.json").read_bytes())
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    loaders = {}
    classes: list[str] = []
    for split in SPLITS:
        annotations = json.loads((directory / f"annotations/{split}.json").read_bytes())
        if classes and classes != annotations["classes"]:
            raise ValueError("Inconsistent class order")
        classes = annotations["classes"]
        records: list[Annotation] = annotations["images"]
        if split == "train" and max_train_samples is not None and max_train_samples < len(records):
            labels = [r["label"] for r in records]
            stratify = (
                labels
                if min(max_train_samples, len(records) - max_train_samples) >= len(classes)
                else None
            )
            records, _ = train_test_split(
                records, train_size=max_train_samples, random_state=seed, stratify=stratify
            )

        pixels = np.empty((len(records), 32, 32, 3), dtype=np.uint8)
        for index, record in enumerate(records):
            with Image.open(directory / record["file_name"]) as image:
                pixels[index] = np.asarray(image.convert("RGB"))
        inputs = torch.from_numpy(normalize(pixels, mean, std))
        targets = torch.tensor([r["label"] for r in records])
        loaders[split] = DataLoader(
            TensorDataset(inputs, targets),
            batch_size=batch_size,
            shuffle=split == "train",
            generator=torch.Generator().manual_seed(seed),
        )
    return loaders, classes
