
import base64
import json
import logging
import os

from botocore.exceptions import (
    ClientError,
    BotoCoreError,
)

from schemas import (
    validate_request_id,
    validate_filters,
    validate_update,
)

from feedback_repository import (
    get_feedback,
    list_feedback,
    update_feedback,
    FeedbackNotFound,
    RevisionConflict,
)


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

ADMIN_GROUP = os.getenv("ADMIN_GROUP", "admin")
CORS_ORIGIN = os.getenv("CORS_ORIGIN", "")


def response(status_code, body):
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
    status_code,
    code,
    message,
    request_id=None,
    retryable=False,
):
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


def is_admin(claims):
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


def parse_body(event):
    body = event.get("body")

    if event.get("isBase64Encoded"):
        body = base64.b64decode(
            body,
            validate=True,
        ).decode("utf-8")

    if isinstance(body, str):
        body = json.loads(body)

    if not isinstance(body, dict):
        raise ValueError("Invalid request body")

    return body


def public_detail(item):
    return {
        key: value
        for key, value in item.items()
        if key not in {
            "input_hash",
            "created_sort_key",
            "project_id",
        }
    }


def lambda_handler(event, context):
    method = event.get("httpMethod")
    request_id = None

    if method == "OPTIONS":
        return response(200, {})

    claims = (
        event.get("requestContext", {})
        .get("authorizer", {})
        .get("claims", {})
    )

    if not is_admin(claims):
        return error_response(
            403,
            "FORBIDDEN",
            "Administrator access is required.",
        )

    try:
        path_params = (
            event.get("pathParameters") or {}
        )

        raw_request_id = path_params.get(
            "request_id"
        )

        if raw_request_id:
            request_id = validate_request_id(
                raw_request_id
            )

        # GET /feedback
        if method == "GET" and not request_id:
            filters = validate_filters(
                event.get("queryStringParameters")
                or {}
            )

            return response(
                200,
                list_feedback(filters),
            )

        # GET /feedback/{request_id}
        if method == "GET" and request_id:
            item = get_feedback(request_id)

            return response(
                200,
                public_detail(item),
            )

        # PATCH /feedback/{request_id}
        if method == "PATCH" and request_id:
            body = parse_body(event)
            update = validate_update(body)

            result = update_feedback(
                request_id,
                update["revision"],
                update["updates"],
                reviewer_id=claims.get("sub"),
            )

            return response(
                200,
                {
                    "request_id": request_id,
                    "status": "updated",
                    "category": result["category"],
                    "sentiment": result["sentiment"],
                    "needs_review": (
                        result["needs_review"]
                    ),
                    "manually_modified": True,
                    "revision": result["revision"],
                    "category_review": result.get("category_review"),
                    "sentiment_review": result.get("sentiment_review"),
                },
            )

        return error_response(
            404,
            "NOT_FOUND",
            "Endpoint not found.",
        )

    except (ValueError, TypeError, KeyError):
        return error_response(
            400,
            "INVALID_REQUEST",
            "Invalid request parameters.",
            request_id,
        )

    except FeedbackNotFound:
        return error_response(
            404,
            "FEEDBACK_NOT_FOUND",
            "Feedback does not exist.",
            request_id,
        )

    except RevisionConflict:
        return error_response(
            409,
            "REVISION_CONFLICT",
            "Feedback has already been modified.",
            request_id,
        )

    except (ClientError, BotoCoreError) as exc:
        logger.error(
            "Database error type=%s",
            type(exc).__name__,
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
            "CRUD error type=%s",
            type(exc).__name__,
        )

        return error_response(
            500,
            "INTERNAL_ERROR",
            "Request processing failed.",
            request_id,
            True,
        )

