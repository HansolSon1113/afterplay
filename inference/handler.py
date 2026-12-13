
import base64
import json
import logging
import time

from botocore.exceptions import (
    BotoCoreError,
    ClientError,
)

from pydantic import ValidationError

from config import (
    LOG_LEVEL,
    ADMIN_GROUP,
    CORS_ORIGIN,
    MAX_INPUT_LENGTH,
    PROJECT_ID,
)

from schemas import AnalysisRequest

from services.analysis_service import (
    analysis_service,
    RequestConflictError,
)


logging.getLogger().setLevel(LOG_LEVEL)

logger = logging.getLogger(__name__)

cold_start = True


def response(status_code: int, body: dict) -> dict:
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
    }

    if CORS_ORIGIN:
        headers.update({
            "Access-Control-Allow-Origin": CORS_ORIGIN,
            "Access-Control-Allow-Headers": (
                "Content-Type,Authorization"
            ),
            "Access-Control-Allow-Methods": (
                "GET,POST,PATCH,OPTIONS"
            ),
        })

    return {
        "statusCode": status_code,
        "headers": headers,
        "body": json.dumps(
            body,
            ensure_ascii=False,
            allow_nan=False,
        ),
    }


def error_response(
    status_code: int,
    code: str,
    message: str,
    request_id=None,
    retryable=False,
) -> dict:

    return response(
        status_code,
        {
            "request_id": request_id,
            "status": "failed",
            "error": {
                "code": code,
                "message": message,
                "retryable": retryable,
            },
        },
    )


def is_admin(event: dict) -> bool:
    claims = (
        event.get("requestContext", {})
        .get("authorizer", {})
        .get("claims", {})
    )

    groups = claims.get("cognito:groups", [])

    if isinstance(groups, str):
        groups = [
            group.strip().strip("\"'")
            for group in groups.strip("[]").split(",")
        ]

    return (
        isinstance(groups, list)
        and ADMIN_GROUP in groups
    )


def parse_body(event: dict) -> dict:
    body = event.get("body")

    if event.get("isBase64Encoded"):
        body = base64.b64decode(
            body,
            validate=True,
        ).decode("utf-8")

    if isinstance(body, str):
        body = json.loads(body)

    if not isinstance(body, dict):
        raise ValueError("INVALID_REQUEST")

    return body


def emit_metrics(
    success: bool,
    latency_ms: int,
    needs_review=False,
):
    metrics = {
        "AnalysisSuccess": int(success),
        "AnalysisFailure": int(not success),
        "InferenceLatency": latency_ms,
        "LowConfidenceCount": int(needs_review),
    }

    print(json.dumps({
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [{
                "Namespace": "AFTERPLAY",
                "Dimensions": [["Project"]],
                "Metrics": [
                    {
                        "Name": name,
                        "Unit": (
                            "Milliseconds"
                            if name == "InferenceLatency"
                            else "Count"
                        ),
                    }
                    for name in metrics
                ],
            }],
        },
        "Project": PROJECT_ID,
        **metrics,
    }))


def public_record(record: dict) -> dict:
    fields = (
        "request_id",
        "status",
        "category",
        "category_confidence",
        "category_probabilities",
        "keywords",
        "summary",
        "evidence",
        "needs_review",
        "model_version",
        "pipeline_version",
        "latency_ms",
        "created_at",
        "similar_feedback",
        "revision",
    )

    return {
        field: record.get(field)
        for field in fields
    }


def lambda_handler(event, context):
    global cold_start

    start = time.perf_counter()
    request_id = None
    success = False
    needs_review = False

    logger.info(
        "request_started cold_start=%s",
        cold_start,
    )

    cold_start = False

    if event.get("httpMethod") == "OPTIONS":
        return response(200, {})

    if not is_admin(event):
        return error_response(
            403,
            "FORBIDDEN",
            "Administrator access is required.",
        )

    try:
        body = parse_body(event)

        raw_input = body.get("input")

        if isinstance(raw_input, str):
            if not raw_input.strip():
                return error_response(
                    400,
                    "EMPTY_INPUT",
                    "Input must not be empty.",
                )

            if len(raw_input) > MAX_INPUT_LENGTH:
                return error_response(
                    400,
                    "INPUT_TOO_LONG",
                    "Input exceeds maximum length.",
                )

        request = AnalysisRequest.model_validate(body)

        request_id = str(request.request_id)

        record = analysis_service.analyze(request)

        success = True
        needs_review = bool(
            record.get("needs_review", False)
        )

        return response(
            200,
            public_record(record),
        )

    except ValidationError as exc:
        # Input validation errors only before request_id
        # has been assigned. Later failures are model errors.
        if request_id is None:
            return error_response(
                400,
                "INVALID_REQUEST",
                "Invalid request schema.",
            )

        logger.error(
            "Model output validation failed request_id=%s",
            request_id,
        )

        return error_response(
            500,
            "INFERENCE_ERROR",
            "Model returned an invalid response.",
            request_id,
            True,
        )

    except RequestConflictError:
        return error_response(
            409,
            "REQUEST_ID_CONFLICT",
            "The request_id already has different input.",
            request_id,
        )

    except ValueError as exc:
        if str(exc) == "EMPTY_INPUT":
            return error_response(
                400,
                "EMPTY_INPUT",
                "Input must not be empty.",
                request_id,
            )

        if request_id is None:
            return error_response(
                400,
                "INVALID_REQUEST",
                "Invalid request body.",
            )

        return error_response(
            500,
            "INFERENCE_ERROR",
            "Analysis failed.",
            request_id,
            True,
        )

    except TimeoutError:
        return error_response(
            504,
            "TIMEOUT",
            "Model processing timed out.",
            request_id,
            True,
        )

    except (ClientError, BotoCoreError) as exc:
        logger.error(
            "Database error type=%s request_id=%s",
            type(exc).__name__,
            request_id,
        )

        return error_response(
            503,
            "DATABASE_ERROR",
            "Database operation failed.",
            request_id,
            True,
        )

    except Exception as exc:
        logger.error(
            "Inference error type=%s request_id=%s",
            type(exc).__name__,
            request_id,
        )

        return error_response(
            500,
            "INFERENCE_ERROR",
            "Feedback analysis failed.",
            request_id,
            True,
        )

    finally:
        if request_id is not None:
            emit_metrics(
                success=success,
                latency_ms=round(
                    (time.perf_counter() - start)
                    * 1000
                ),
                needs_review=needs_review,
            )

