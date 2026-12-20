import json
import math

import httpx
import numpy as np
from sklearn.metrics import accuracy_score, f1_score  # type: ignore[import-untyped]

from ds_project.data.s3 import connect_s3
from ds_project.serving.config import Config, download, parser, read_config, test_data


def prediction(
    response: httpx.Response, model: Config, classes: list[str]
) -> tuple[int, list[float]]:
    response.raise_for_status()
    result = response.json()
    index = result["class_id"]
    probabilities = result["probabilities"]
    if (
        type(index) is not int
        or not isinstance(probabilities, list)
        or len(probabilities) != len(classes)
        or not all(type(p) in (float, int) and 0 <= p <= 1 for p in probabilities)
        or not math.isclose(sum(probabilities), 1, abs_tol=1e-6)
        or index != np.argmax(probabilities)
        or result["class_name"] != classes[index]
        or result["model_name"] != model["name"]
        or result["model_version"] != model["version"]
    ):
        raise ValueError("Invalid prediction")
    return index, probabilities


def main() -> None:
    cli = parser()
    cli.add_argument("--loss-tolerance", type=float, default=1e-4)
    cli.add_argument("--accuracy-tolerance", type=float, default=1e-3)
    cli.add_argument("--f1-tolerance", type=float, default=1e-3)
    args = cli.parse_args()
    model = read_config(args.config)["model"]
    directory, classes, records = test_data(model)
    client, _ = connect_s3()
    reference = json.loads(download(client, model["bucket"], model["s3_path"] + "/metrics.json"))[
        "test"
    ]
    targets = []
    predictions = []
    losses = []
    with httpx.Client(base_url=args.url, timeout=15) as api:
        for record in records:
            image = directory / record["file_name"]
            response = api.post(
                "/predict", files={"file": (image.name, image.read_bytes(), "image/png")}
            )
            index, probs = prediction(response, model, classes)
            label = record["label"]
            targets.append(label)
            predictions.append(index)
            losses.append(-math.log(max(probs[label], np.finfo(np.float64).tiny)))
    observed = {
        "loss": np.mean(losses, dtype=np.float64),
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(
            targets,
            predictions,
            labels=list(range(len(classes))),
            average="macro",
            zero_division=0,
        ),
    }
    tolerances = {
        "loss": args.loss_tolerance,
        "accuracy": args.accuracy_tolerance,
        "macro_f1": args.f1_tolerance,
    }
    print("| Метрика | Обучение | Сервис | Абсолютная разница |")
    print("|---|---:|---:|---:|")
    passed = True
    for name, value in observed.items():
        diff = abs(reference[name] - value)
        print(f"| {name} | {reference[name]:.9f} | {value:.9f} | {diff:.9f} |")
        if not diff <= tolerances[name]:
            passed = False
    if not passed:
        raise SystemExit("Test metrics exceed tolerance")


if __name__ == "__main__":
    main()
