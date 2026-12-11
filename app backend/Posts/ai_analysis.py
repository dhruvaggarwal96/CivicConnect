"""Private bridge between CivicConnect and the road-condition ML service."""

import base64
import json
import logging
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from django.conf import settings

logger = logging.getLogger(__name__)

SUPPORTED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
ISSUE_TO_CATEGORY = {
    "pothole": "pothole",
    "garbage": "garbage",
    "waterlogging": "waterlogging",
}


class ModelAnalysisError(Exception):
    """A useful, safe message for the standalone Model Lab."""


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mime_type(photo):
    content_type = (getattr(photo, "content_type", "") or "").lower()
    return content_type if content_type in SUPPORTED_MIME_TYPES else None


def _analysis_failure(message, *, raise_on_failure):
    if raise_on_failure:
        raise ModelAnalysisError(message)
    return None


def analyze_problem_photo(photo, *, raise_on_failure=False):
    """Return normalized inference metadata, or ``None`` when unavailable.

    This method intentionally swallows transport/provider failures. A report
    is evidence from a citizen, not a model job, so it is saved even if ML is
    offline. The calling code records only successful, supported detections.
    """
    service_url = settings.ML_SERVICE_URL
    mime_type = _mime_type(photo)
    if not service_url:
        return _analysis_failure("The ML service URL is not configured.", raise_on_failure=raise_on_failure)
    if not mime_type:
        return _analysis_failure("Use a JPG, PNG, or WEBP image.", raise_on_failure=raise_on_failure)

    try:
        photo.seek(0)
        image_bytes = photo.read()
        photo.seek(0)
        request_body = json.dumps(
            {
                "imageBase64": base64.b64encode(image_bytes).decode("ascii"),
                "mimeType": mime_type,
            }
        ).encode("utf-8")
        request = Request(
            f"{service_url}/predict",
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=settings.ML_SERVICE_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        logger.info("ML analysis service returned HTTP %s: %s", error.code, error)
        return _analysis_failure(
            f"The ML service returned HTTP {error.code}. Check that the model service and Roboflow configuration are running.",
            raise_on_failure=raise_on_failure,
        )
    except (URLError, TimeoutError, ValueError, OSError) as error:
        logger.info("ML analysis was unavailable for a CivicConnect report: %s", error)
        return _analysis_failure(
            "The ML service could not be reached. Start the service on the configured ML_SERVICE_URL.",
            raise_on_failure=raise_on_failure,
        )

    predictions = payload.get("predictions")
    if not isinstance(predictions, list):
        return _analysis_failure(
            "The ML service returned an invalid prediction response.",
            raise_on_failure=raise_on_failure,
        )

    supported = []
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        issue_type = prediction.get("class")
        confidence = _safe_float(prediction.get("confidence"))
        if issue_type not in ISSUE_TO_CATEGORY or confidence is None:
            continue
        # Providers sometimes return a percentage instead of a fraction.
        if confidence > 1:
            confidence /= 100
        if 0 <= confidence <= 1:
            supported.append((issue_type, confidence))

    if not supported:
        return _analysis_failure(
            "The model completed the check but found no pothole, garbage, or waterlogging.",
            raise_on_failure=raise_on_failure,
        )

    issue_type, confidence = max(supported, key=lambda item: item[1])
    return {
        "issue_type": issue_type,
        "suggested_category": ISSUE_TO_CATEGORY[issue_type],
        "confidence": confidence,
        "detection_count": len(supported),
        "pothole_count": sum(1 for supported_issue, _ in supported if supported_issue == "pothole"),
        "model_mode": str(payload.get("modelMode") or "unknown")[:20],
        "note": str(payload.get("note") or "")[:2000],
    }
