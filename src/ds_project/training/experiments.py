import argparse
import json
import subprocess
from collections.abc import Iterator
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]


def configurations(path: Path) -> Iterator[dict[str, Any]]:
    series = yaml.safe_load(path.read_text())
    yield yaml.safe_load(Path(series["baseline"]).read_text())
    base = yaml.safe_load(Path(series["base"]).read_text())
    grid = series["grid"]
    for values in product(*grid.values()):
        config = deepcopy(base)
        for key, value in zip(grid, values, strict=True):
            section = config
            *parents, field = key.split(".")
            for part in parents:
                section = section[part]
            if field not in section:
                raise KeyError(key)
            section[field] = value
        train = config["train"]
        config["run_name"] = f"cnn-lr{train['lr']}-bs{train['batch_size']}-seed{config['seed']}"
        yield config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    directory = Path("data/experiment-configs")
    directory.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    results = []
    for index, config in enumerate(configurations(args.config)):
        path = directory / f"run-{index}.yaml"
        result = path.with_suffix(".json")
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        subprocess.run(
            [
                "docker",
                "compose",
                "run",
                "--rm",
                "-e",
                f"GIT_COMMIT={commit}",
                "trainer",
                "--config",
                str(path),
                "--result",
                str(result),
            ],
            check=True,
        )

        results.append(json.loads(result.read_text()))

    baseline, *candidates = results
    best = min(candidates, key=lambda row: row["val"]["loss"])
    print(
        "| Run | Epoch | Val loss | Val accuracy | Val macro-F1 | "
        "Test loss | Test accuracy | Test macro-F1 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in results:
        values = [
            row[split][key]
            for split in ("val", "test")
            for key in ("loss", "accuracy", "macro_f1")
        ]
        scores = " | ".join(f"{value:.4f}" for value in values)
        print(f"| {row['run_name']} | {row['best_epoch']} | {scores} |")
    delta = best["val"]["loss"] - baseline["val"]["loss"]
    print(f"Best CNN: {best['run_name']}. Val loss difference vs baseline: {delta:+.4f}")


if __name__ == "__main__":
    main()
