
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
    GAME_KEY_HEADER,
)

from schemas import AnalysisRequest

from repositories.game_repository import game_repository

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
                "Content-Type,Authorization,X-Game-Key"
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
    project_id=PROJECT_ID,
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
        "GameId": project_id,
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
        **{
            field: record.get(field)
            for field in fields
        },
        "game_id": record.get("project_id"),
        "context": record.get("game_context"),
    }


def header(event: dict, name: str) -> str | None:
    for key, value in (event.get("headers") or {}).items():
        if key.lower() == name:
            return value

    return None


def path_game_id(event: dict) -> str | None:
    """game_id of the game ingestion route POST /games/{game_id}/feedback."""
    return (event.get("pathParameters") or {}).get("game_id")


def lambda_handler(event, context):
    global cold_start

    if "Records" in event:
        for record in event["Records"]:
            if record.get("eventSource") != "aws:dynamodb" or record.get("eventName") != "INSERT":
                continue
            image = record["dynamodb"]["NewImage"]
            if image.get("status", {}).get("S") == "submitted":
                started = time.perf_counter()
                result = analysis_service.process_submission(image["request_id"]["S"])
                if result is not None:
                    emit_metrics(
                        success=result["status"] == "completed",
                        latency_ms=round((time.perf_counter() - started) * 1000),
                        needs_review=bool(result.get("needs_review")),
                        project_id=result.get("project_id", PROJECT_ID),
                    )
        return

    start = time.perf_counter()
    request_id = None
    success = False
    needs_review = False
    project_id = PROJECT_ID
    game_route = path_game_id(event)
    is_submission = (event.get("stageVariables") or {}).get("async_analysis") == "true"

    logger.info(
        "request_started cold_start=%s",
        cold_start,
    )

    cold_start = False

    if event.get("httpMethod") == "OPTIONS":
        return response(200, {})

    # Game route: authenticated by the game's API key (X-Game-Key), not Cognito.
    if game_route is None and not is_admin(event):
        return error_response(
            403,
            "FORBIDDEN",
            "Administrator access is required.",
        )

    try:
        if game_route is not None:
            game = game_repository.authenticate(
                game_route,
                header(event, GAME_KEY_HEADER),
            )

            # Unknown game and wrong key look the same to the caller.
            if game is None:
                return error_response(
                    401,
                    "INVALID_GAME_KEY",
                    "Game ID or game key is invalid.",
                )

            if game.get("status") != "active":
                return error_response(
                    403,
                    "GAME_DISABLED",
                    "This game is disabled.",
                )

            project_id = game_route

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

        if game_route is not None:
            if request.game_id not in (None, game_route):
                return error_response(
                    400,
                    "GAME_ID_MISMATCH",
                    "game_id in the body does not match the path.",
                    request_id,
                )

        elif request.game_id is not None:
            if game_repository.get(request.game_id) is None:
                return error_response(
                    404,
                    "GAME_NOT_FOUND",
                    "Game does not exist.",
                    request_id,
                )

            project_id = request.game_id

        if is_submission:
            record = analysis_service.submit(request, project_id)
        else:
            record = analysis_service.analyze(request, project_id)

        if record["status"] == "submitted":
            return response(202, {"request_id": request_id, "status": "submitted"})
        if record["status"] == "failed":
            return response(
                200 if is_submission else 500,
                {"request_id": request_id, "status": "failed", "error": record["error"]},
            )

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
        if request_id is not None and not is_submission:
            emit_metrics(
                success=success,
                latency_ms=round(
                    (time.perf_counter() - start)
                    * 1000
                ),
                needs_review=needs_review,
                project_id=project_id,
            )

