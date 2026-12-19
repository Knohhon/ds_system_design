import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    dataset: str
    source_url: str
    raw_key: str
    raw_dir: str
    interim_dir: str
    processed_dir: str
    version: str
    val_size: int
    seed: int
    upload_workers: int


def load_config(path: Path) -> DataConfig:
    return DataConfig(**json.loads(path.read_text(encoding="utf-8")))


def version_dir(processed: Path, version: str) -> Path:
    if not version or version in {".", ".."} or Path(version).name != version:
        raise ValueError("Version must be a single directory name")
    return processed / version
