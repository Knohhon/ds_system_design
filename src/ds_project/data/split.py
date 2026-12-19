import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.model_selection import train_test_split  # type: ignore[import-untyped]

from ds_project.data.config import load_config, version_dir
from ds_project.data.convert import Annotation


def split_dataset(source: Path, processed: Path, version: str, val_size: int, seed: int) -> Path:
    output = version_dir(processed, version)
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new --version.")

    annotations = source / "annotations"
    document = json.loads((annotations / "train.json").read_text(encoding="utf-8"))
    records: list[Annotation] = document["images"]
    records.sort(key=lambda item: item["image_id"])
    train, val = train_test_split(
        records,
        test_size=val_size,
        random_state=seed,
        stratify=[item["label"] for item in records],
    )
    metadata = {
        "version": version,
        "splits": {
            "train": len(train),
            "val": len(val),
            "test": len(
                json.loads((annotations / "test.json").read_text(encoding="utf-8"))["images"]
            ),
        },
        "parameters": {"val_size": val_size, "seed": seed},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }

    processed.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed) as directory:
        staging = Path(directory)
        target = staging / "annotations"
        target.mkdir()
        for name, images in (("train", train), ("val", val)):
            images.sort(key=lambda item: item["image_id"])
            document["images"] = images
            (target / f"{name}.json").write_text(
                json.dumps(document, indent=2) + "\n", encoding="utf-8"
            )
        shutil.copyfile(annotations / "test.json", target / "test.json")
        (staging / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        shutil.copytree(source / "images", staging / "images", copy_function=shutil.copyfile)
        staging.rename(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a stratified CIFAR-10 split")
    parser.add_argument("--config", type=Path, default=Path("configs/data.json"))
    parser.add_argument("--interim-dir", type=Path)
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--val-size", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    output = split_dataset(
        (args.interim_dir or Path(config.interim_dir)) / config.dataset,
        (args.processed_dir or Path(config.processed_dir)) / config.dataset,
        args.version if args.version is not None else config.version,
        args.val_size if args.val_size is not None else config.val_size,
        args.seed if args.seed is not None else config.seed,
    )
    print(f"Created split in {output}")


if __name__ == "__main__":
    main()
