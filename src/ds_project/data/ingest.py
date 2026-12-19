import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO
from urllib.request import urlopen

from botocore.exceptions import ClientError  # type: ignore[import-untyped]

from ds_project.data.config import load_config
from ds_project.data.s3 import S3Client, connect_s3, object_exists

# https://github.com/keras-team/keras/blob/master/keras/src/datasets/cifar10.py
CIFAR10_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"


def verify_archive(archive: BinaryIO) -> None:
    archive.seek(0)
    digest = hashlib.sha256()
    while chunk := archive.read(1024 * 1024):
        digest.update(chunk)
    if digest.hexdigest() != CIFAR10_SHA256:
        raise ValueError("CIFAR-10 archive SHA-256 mismatch")
    archive.seek(0)


def ingest(client: S3Client, bucket: str, key: str, source_url: str) -> bool:
    if object_exists(client, bucket, key):
        return False

    with TemporaryFile() as archive:
        with urlopen(source_url, timeout=60) as response:
            shutil.copyfileobj(response, archive)
        verify_archive(archive)
        try:
            client.put_object(Bucket=bucket, Key=key, Body=archive, IfNoneMatch="*")
        except ClientError as error:
            if error.response["ResponseMetadata"]["HTTPStatusCode"] == 412:
                return False
            raise
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload the original CIFAR-10 archive to S3")
    parser.add_argument("--config", type=Path, default=Path("configs/data.json"))
    parser.add_argument("--source-url")
    parser.add_argument("--raw-key")
    args = parser.parse_args()
    config = load_config(args.config)
    key = args.raw_key or config.raw_key
    client, bucket = connect_s3()
    uploaded = ingest(client, bucket, key, args.source_url or config.source_url)
    status = "Uploaded" if uploaded else "Already exists"
    print(f"{status}: s3://{bucket}/{key}")


if __name__ == "__main__":
    main()
