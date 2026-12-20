import argparse
import json
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from dotenv import load_dotenv

from ds_project.data.convert import Annotation
from ds_project.data.s3 import S3Client, connect_s3

type Config = dict[str, Any]


def read_config(path: Path) -> Config:
    load_dotenv(".env")
    config: Config = yaml.safe_load(path.read_text())
    model = config["model"]
    model["name"] = os.getenv("MODEL_NAME") or model["name"]
    model["version"] = os.getenv("MODEL_VERSION") or str(model["version"])
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", model["name"]) or not re.fullmatch(
        r"[1-9][0-9]*", model["version"]
    ):
        raise ValueError("Invalid Triton model name or version")
    return config


def parser() -> argparse.ArgumentParser:
    load_dotenv(".env")
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", type=Path, default=Path("configs/serving.yaml"))
    port = os.getenv("SERVING_PORT", "8080")
    cli.add_argument("--url", default=os.getenv("SERVING_URL", f"http://localhost:{port}"))
    return cli


def download(client: S3Client, bucket: str, key: str) -> bytes:
    with BytesIO() as stream:
        client.download_fileobj(bucket, key, stream)
        return stream.getvalue()


def run_config(client: S3Client, model: Config) -> Config:
    run: Config = yaml.safe_load(
        download(client, model["bucket"], model["s3_path"] + "/config.yaml")
    )
    if model["s3_path"] != f"models/{run['experiment_name']}/{run['run_name']}":
        raise ValueError("Run configuration does not match S3 path")
    return run


def test_data(model: Config) -> tuple[Path, list[str], list[Annotation]]:
    from ds_project.training.dataset import cache_dataset

    client, bucket = connect_s3()
    prefix = run_config(client, model)["data"]["s3_path"]
    directory = cache_dataset(client, bucket, prefix)
    annotations = json.loads((directory / "annotations/test.json").read_bytes())
    records: list[Annotation] = annotations["images"]
    if len(records) != 10000 or len({r["image_id"] for r in records}) != 10000:
        raise ValueError("Expected 10,000 distinct CIFAR-10 test images")
    return directory, annotations["classes"], records


if __name__ == "__main__":
    model = read_config(parser().parse_args().config)["model"]
    root = Path(os.getenv("MODEL_REPOSITORY", "model_repository")) / model["name"]
    data = Path(os.getenv("SERVING_DATA", "data/serving"))
    for path in (
        root / model["version"] / "model.onnx",
        root / "config.pbtxt",
        data / "stats.json",
        data / "classes.json",
    ):
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Run make export first.")
