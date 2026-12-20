import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image

from ds_project.serving.config import read_config
from ds_project.serving.preprocessing import metadata, preprocess


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model = read_config(Path(os.getenv("SERVING_CONFIG", "configs/serving.yaml")))["model"]
    app.state.model = model
    app.state.endpoint = f"/v2/models/{model['name']}/versions/{model['version']}"
    app.state.preprocessing = metadata(Path(os.getenv("SERVING_DATA", "data/serving")))
    async with httpx.AsyncClient(
        base_url=os.getenv("TRITON_URL", "http://localhost:8000"), timeout=10
    ) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    try:
        for path in ("/v2/health/ready", app.state.endpoint + "/ready"):
            response = await app.state.client.get(path)
            response.raise_for_status()
    except httpx.HTTPError as error:
        raise HTTPException(503, "Triton or the configured model is not ready") from error
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile) -> dict[str, object]:
    mean, std, classes = app.state.preprocessing
    try:
        tensor = preprocess(await file.read(), mean, std)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Expected a valid PNG or JPEG image") from error
    payload = {
        "inputs": [
            {
                "name": "input",
                "shape": list(tensor.shape),
                "datatype": "FP32",
                "data": tensor.ravel().tolist(),
            }
        ],
        "outputs": [{"name": "logits"}],
    }
    try:
        response = await app.state.client.post(app.state.endpoint + "/infer", json=payload)
        response.raise_for_status()
        output = response.json()["outputs"][0]
        logits = np.asarray(output["data"], dtype=np.float64).reshape(-1)
        if (
            output["name"] != "logits"
            or logits.size != len(classes)
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Invalid logits")
    except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as error:
        raise HTTPException(502, "Triton inference failed") from error
    weights = np.exp(logits - logits.max())
    index = int(logits.argmax())
    model = app.state.model
    return {
        "class_id": index,
        "class_name": classes[index],
        "probabilities": (weights / weights.sum()).tolist(),
        "model_name": model["name"],
        "model_version": model["version"],
    }
