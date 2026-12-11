"""Road-condition inference service.

The Node API sends the photo bytes here. This service keeps the Roboflow key on the
server and returns only normalized detections to the API.
"""

import base64
import os
from pathlib import Path
from typing import Literal

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

load_dotenv(Path(__file__).with_name(".env"))

app = FastAPI(title="Urban Intelligence Road Model", version="1.0.0")
MAX_IMAGE_BYTES = 8 * 1024 * 1024
# These are the three labels presented by the Model Lab.  Keep the public
# vocabulary stable even when a Roboflow project uses a synonym such as
# "flood" or "water_logging".
SUPPORTED_ISSUES = {"pothole", "garbage", "waterlogging"}


class PredictionRequest(BaseModel):
    imageBase64: str
    mimeType: Literal["image/jpeg", "image/png", "image/webp"]


def normalize_issue(value: str | None) -> str | None:
    value = (value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "potholes": "pothole",
        "road_damage": "pothole",
        "trash": "garbage",
        "waste": "garbage",
        "garbage_overflow": "garbage",
        "water_logging": "waterlogging",
        "waterlogged": "waterlogging",
        "flood": "waterlogging",
        "flooding": "waterlogging",
    }
    value = aliases.get(value, value)
    return value if value in SUPPORTED_ISSUES else None


def convert_prediction(prediction: dict) -> dict | None:
    issue_type = normalize_issue(prediction.get("class") or prediction.get("issueType"))
    if issue_type is None:
        return None
    confidence = float(prediction.get("confidence", 0))
    if confidence > 1:
        confidence /= 100
    return {
        "class": issue_type,
        "confidence": confidence,
        "x": float(prediction.get("x", 0)),
        "y": float(prediction.get("y", 0)),
        "width": float(prediction.get("width", 0)),
        "height": float(prediction.get("height", 0)),
    }


def infer_with_roboflow(image_base64: str) -> dict:
    api_key = os.getenv("ROBOFLOW_API_KEY")
    model_id = os.getenv("ROBOFLOW_MODEL_ID")
    inference_url = os.getenv("ROBOFLOW_INFERENCE_URL") or (
        f"https://detect.roboflow.com/{model_id}" if model_id else None
    )
    if not api_key or not inference_url:
        raise HTTPException(
            status_code=503,
            detail=(
                "Roboflow is not configured. Set ROBOFLOW_API_KEY and either "
                "ROBOFLOW_MODEL_ID or ROBOFLOW_INFERENCE_URL on the ML server."
            ),
        )

    try:
        response = requests.post(
            inference_url,
            params={"api_key": api_key, "image_type": "base64", "confidence": 0.4},
            data=image_base64,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=25,
        )
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as error:
        status = error.response.status_code if error.response is not None else "connection error"
        raise HTTPException(
            status_code=502,
            detail=f"Roboflow inference failed ({status}). Check the configured model endpoint and API key.",
        ) from error

    predictions = [converted for item in result.get("predictions", []) if (converted := convert_prediction(item))]
    image = result.get("image", {})
    return {
        "modelMode": "roboflow",
        "note": "Roboflow hosted model prediction.",
        "imageWidth": image.get("width"),
        "imageHeight": image.get("height"),
        "predictions": predictions,
    }


@app.get("/health")
def health() -> dict:
    is_configured = bool(
        os.getenv("ROBOFLOW_API_KEY")
        and (os.getenv("ROBOFLOW_MODEL_ID") or os.getenv("ROBOFLOW_INFERENCE_URL"))
    )
    return {
        "status": "ok",
        "provider": "roboflow" if is_configured else "unconfigured",
    }


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    try:
        image_bytes = base64.b64decode(request.imageBase64, validate=True)
    except ValueError as error:
        raise HTTPException(status_code=400, detail="Photo data is not valid base64.") from error
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Photo must be between 1 byte and 8 MB.")

    if os.getenv("ROBOFLOW_API_KEY") and (
        os.getenv("ROBOFLOW_MODEL_ID") or os.getenv("ROBOFLOW_INFERENCE_URL")
    ):
        return infer_with_roboflow(request.imageBase64)

    raise HTTPException(
        status_code=503,
        detail="Road model is not ready. Configure Roboflow before running detection.",
    )
