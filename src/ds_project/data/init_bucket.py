import os

from botocore.exceptions import ClientError  # type: ignore[import-untyped]

from ds_project.data.s3 import S3Client, connect_s3


def ensure_bucket(client: S3Client, bucket: str) -> None:
    try:
        client.head_bucket(Bucket=bucket)
    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
            raise
        client.create_bucket(Bucket=bucket)


def main() -> None:
    client, bucket = connect_s3()
    ensure_bucket(client, bucket)
    ensure_bucket(client, os.getenv("MLFLOW_BUCKET", "mlflow"))
    print(f"S3 bucket ready: {bucket}")


if __name__ == "__main__":
    main()
