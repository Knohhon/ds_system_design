import argparse
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import mlflow
import numpy as np
import torch
import yaml  # type: ignore[import-untyped]
from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score  # type: ignore[import-untyped]
from torch import nn
from torch.utils.data import DataLoader

from ds_project.data.s3 import connect_s3, prefix_exists
from ds_project.training.dataset import cache_dataset, make_loaders
from ds_project.training.models import build_model


def parameters(config: dict[str, Any], prefix: str = "") -> dict[str, str]:
    result = {}
    for key, value in config.items():
        name = prefix + key
        if isinstance(value, dict) and value:
            result.update(parameters(value, name + "."))
        else:
            result[name] = value if isinstance(value, str) else json.dumps(value)
    return result


def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    classes: list[str],
    matrix: Path | None = None,
) -> dict[str, float]:
    model.eval()
    targets: list[int] = []
    predictions: list[int] = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(inputs)
            total_loss += criterion(logits, labels).item()
            targets.extend(labels.tolist())
            predictions.extend(logits.argmax(dim=1).tolist())

    indices = list(range(len(classes)))
    if matrix is not None:
        display = ConfusionMatrixDisplay.from_predictions(
            targets, predictions, labels=indices, display_labels=classes, xticks_rotation=90
        )
        display.figure_.savefig(matrix, bbox_inches="tight")
        plt.close(display.figure_)
    return {
        "loss": total_loss / len(targets),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(
            f1_score(targets, predictions, labels=indices, average="macro", zero_division=0)
        ),
    }


def train(config: dict[str, Any], dataset: Path, output: Path) -> None:
    options = config["train"]
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loaders, classes = make_loaders(
        dataset, options["batch_size"], seed, config["data"].get("max_train_samples")
    )
    model = build_model(config["model"]["type"], len(classes), **config["model"]["params"])
    optimizer = torch.optim.Adam(model.parameters(), lr=options["lr"])
    criterion = nn.CrossEntropyLoss()
    checkpoint = output / "model.pt"
    best_loss = float("inf")
    best_epoch = 0
    start = perf_counter()
    for epoch in range(1, options["epochs"] + 1):
        model.train()
        for inputs, labels in loaders["train"]:
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()

        val = evaluate(model, loaders["val"], classes)
        mlflow.log_metrics({f"val_{k}": v for k, v in val.items()}, step=epoch)
        if val["loss"] < best_loss:
            best_loss = val["loss"]
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)

    duration = perf_counter() - start
    if not best_epoch:
        raise ValueError("No checkpoint with finite validation loss")
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    val = evaluate(model, loaders["val"], classes, output / "confusion_matrix.png")
    test = evaluate(model, loaders["test"], classes)
    summary = {"best_epoch": best_epoch, "training_time_seconds": duration}
    mlflow.log_metrics(
        {
            **summary,
            **{f"best_val_{k}": v for k, v in val.items()},
            **{f"test_{k}": v for k, v in test.items()},
        }
    )
    metrics = {**summary, "val": val, "test": test}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    client, bucket = connect_s3()
    destination = os.environ["MLFLOW_BUCKET"]
    experiment = config["experiment_name"]
    name = config["run_name"]
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name) as run, TemporaryDirectory() as tmp:
        prefix = f"models/{experiment}/{name}/"
        if prefix_exists(client, destination, prefix):
            name = f"{name}-{run.info.run_id[:8]}"
            config["run_name"] = name
            mlflow.set_tag("mlflow.runName", name)
            prefix = f"models/{experiment}/{name}/"
        output = Path(tmp)
        mlflow.log_params({**parameters(config), "git_commit": os.environ["GIT_COMMIT"]})
        (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        dataset = cache_dataset(client, bucket, config["data"]["s3_path"])
        train(config, dataset, output)
        mlflow.log_artifacts(tmp)
        for filename in ("model.pt", "config.yaml", "metrics.json"):
            with (output / filename).open("rb") as body:
                client.put_object(
                    Bucket=destination, Key=prefix + filename, Body=body, IfNoneMatch="*"
                )

        if args.result:
            metrics = json.loads((output / "metrics.json").read_text())
            args.result.write_text(json.dumps({"run_name": name, **metrics}))


if __name__ == "__main__":
    main()
