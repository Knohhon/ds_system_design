import os
from typing import BinaryIO, Protocol

import boto3  # type: ignore[import-untyped]
from botocore.config import Config  # type: ignore[import-untyped]
from botocore.exceptions import ClientError  # type: ignore[import-untyped]
from dotenv import load_dotenv


class S3Client(Protocol):
    def head_bucket(self, *, Bucket: str) -> object: ...
    def create_bucket(self, *, Bucket: str) -> object: ...
    def head_object(self, *, Bucket: str, Key: str) -> object: ...
    def list_objects_v2(self, *, Bucket: str, Prefix: str, MaxKeys: int) -> dict[str, object]: ...
    def download_fileobj(self, Bucket: str, Key: str, Fileobj: BinaryIO) -> None: ...
    def put_object(self, *, Bucket: str, Key: str, Body: BinaryIO, IfNoneMatch: str) -> object: ...


def connect_s3() -> tuple[S3Client, str]:
    load_dotenv(".env")
    client = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["S3_SECRET_KEY"],
        region_name=os.environ["S3_REGION"],
        config=Config(s3={"addressing_style": "path"}),
    )
    return client, os.environ["S3_BUCKET"]


def object_exists(client: S3Client, bucket: str, key: str) -> bool:
    try:
        client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise
    return True


def prefix_exists(client: S3Client, bucket: str, prefix: str) -> bool:
    result = client.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1)
    return bool(result.get("Contents"))
