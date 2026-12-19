import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from ds_project.data.config import load_config
from ds_project.data.ingest import verify_archive
from ds_project.data.s3 import S3Client, connect_s3


def download(client: S3Client, bucket: str, key: str, raw_dir: Path) -> Path:
    destination = raw_dir / Path(key).name
    raw_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=raw_dir) as staging:
        archive = Path(staging) / destination.name
        with archive.open("w+b") as stream:
            client.download_fileobj(bucket, key, stream)
            verify_archive(stream)
        archive.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify CIFAR-10 from S3")
    parser.add_argument("--config", type=Path, default=Path("configs/data.json"))
    parser.add_argument("--raw-key")
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    key = args.raw_key or config.raw_key
    client, bucket = connect_s3()
    destination = download(client, bucket, key, args.raw_dir or Path(config.raw_dir))
    print(f"Downloaded and verified s3://{bucket}/{key} -> {destination}")


if __name__ == "__main__":
    main()
