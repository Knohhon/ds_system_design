import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import batched
from pathlib import Path

from ds_project.data.config import load_config, version_dir
from ds_project.data.s3 import S3Client, connect_s3, prefix_exists


def prepare_publication(directory: Path) -> tuple[dict[str, bytes], dict[str, str], bytes]:
    metadata = json.loads((directory / "metadata.json").read_bytes())
    if metadata["version"] != directory.name:
        raise ValueError("Version does not match local metadata")

    files = {"stats.json": (directory / "stats.json").read_bytes()}
    counts: dict[str, int] = {}
    images: dict[str, str] = {}
    for split in ("train", "val", "test"):
        path = f"annotations/{split}.json"
        files[path] = (directory / path).read_bytes()
        records = json.loads(files[path])["images"]
        counts[split] = len(records)
        for record in records:
            name = record["file_name"]
            if name in images:
                raise ValueError(f"Duplicate image in annotations: {name}")
            images[name] = record["sha256"]

    if counts != metadata["splits"]:
        raise ValueError("Split sizes do not match local metadata")
    available = {f"images/{path.name}" for path in (directory / "images").glob("*.png")}
    if images.keys() != available:
        raise ValueError("PNG files do not match annotations")

    manifest = {
        "version": directory.name,
        "splits": counts,
        "parameters": metadata["parameters"],
        "git_commit": metadata["git_commit"],
        "files": [
            {"path": path, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for path, data in files.items()
        ],
    }
    return files, images, (json.dumps(manifest, indent=2) + "\n").encode()


def publish(client: S3Client, bucket: str, directory: Path, workers: int) -> str:
    prefix = f"processed/{directory.parent.name}/{directory.name}/"
    if workers < 1:
        raise ValueError("Upload workers must be positive")
    if prefix_exists(client, bucket, prefix):
        raise FileExistsError(f"s3://{bucket}/{prefix} already exists. Choose a new --version.")

    files, images, manifest = prepare_publication(directory)

    def upload(path: str, data: bytes) -> None:
        with BytesIO(data) as body:
            client.put_object(Bucket=bucket, Key=prefix + path, Body=body, IfNoneMatch="*")

    def upload_image(path: str) -> None:
        data = (directory / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != images[path]:
            raise ValueError(f"Image SHA-256 mismatch: {path}")
        upload(path, data)

    for path, data in files.items():
        upload(path, data)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in batched(images, 1024):
            list(pool.map(upload_image, batch))
    upload("manifest.json", manifest)
    return prefix


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish a processed dataset version to S3")
    parser.add_argument("--config", type=Path, default=Path("configs/data.json"))
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--upload-workers", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    directory = version_dir(
        (args.processed_dir or Path(config.processed_dir)) / config.dataset,
        args.version if args.version is not None else config.version,
    )
    workers = args.upload_workers if args.upload_workers is not None else config.upload_workers
    client, bucket = connect_s3()
    try:
        prefix = publish(client, bucket, directory, workers)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(f"Published s3://{bucket}/{prefix}")


if __name__ == "__main__":
    main()
