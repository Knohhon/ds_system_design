import argparse
import json
import os
from io import BytesIO
from pathlib import Path
from string import Template

import numpy as np

from ds_project.data.s3 import connect_s3
from ds_project.serving.config import download, read_config, run_config
from ds_project.serving.preprocessing import parse_metadata


def export(config: Path) -> None:
    import onnxruntime as ort  # type: ignore[import-not-found]
    import torch

    from ds_project.training.models import build_model

    settings = read_config(config)
    model = settings["model"]
    client, bucket = connect_s3()
    run = run_config(client, model)
    weights = download(client, model["bucket"], model["s3_path"] + "/model.pt")
    prefix = run["data"]["s3_path"].rstrip("/")
    directory = Path(os.getenv("SERVING_DATA", "data/serving"))
    directory.mkdir(parents=True, exist_ok=True)
    stats = download(client, bucket, f"{prefix}/stats.json")
    annotations = json.loads(download(client, bucket, f"{prefix}/annotations/test.json"))
    _, _, classes = parse_metadata(json.loads(stats), annotations["classes"])
    architecture = run["model"]
    network = build_model(architecture["type"], len(classes), **architecture["params"])
    network.load_state_dict(torch.load(BytesIO(weights), map_location="cpu", weights_only=True))
    network.eval()
    root = Path(os.getenv("MODEL_REPOSITORY", "model_repository")) / model["name"]
    path = root / model["version"] / "model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = BytesIO()
    inputs = torch.randn(2, 3, 32, 32)
    torch.onnx.export(
        network,
        inputs,
        buffer,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        for size in (1, 2):
            batch = inputs[:size]
            logits = session.run(["logits"], {"input": batch.numpy()})[0]
            np.testing.assert_allclose(logits, network(batch).numpy(), rtol=1e-4, atol=1e-5)
    template = Template(Path("configs/triton/config.pbtxt").read_text())
    text = template.substitute(**model, **settings["triton"], classes=len(classes))
    path.write_bytes(buffer.getvalue())
    (root / "config.pbtxt").write_text(text)
    (directory / "stats.json").write_bytes(stats)
    (directory / "classes.json").write_text(json.dumps(classes) + "\n")
    print(f"Verified ONNX for batches 1 and 2: {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", type=Path, required=True)
    export(cli.parse_args().config)
