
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
    validate_game_id,
    validate_game_create,
    validate_game_update,
)

from feedback_repository import (
    get_feedback,
    list_feedback,
    update_feedback,
    FeedbackNotFound,
    RevisionConflict,
)

from game_repository import (
    create_game,
    get_game,
    list_games,
    update_game,
    delete_game,
    rotate_api_key,
    GameNotFound,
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
                "GET,POST,PATCH,DELETE,OPTIONS"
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
    detail = {
        key: value
        for key, value in item.items()
        if key not in {
            "input_hash",
            "created_sort_key",
            "project_id",
            "embedding_b64",
        }
    }
    detail["game_id"] = item.get("project_id")

    return detail


def is_games_path(event):
    resource = event.get("resource") or event.get("path") or ""

    return resource.startswith("/games")


def handle_games(event, method, claims):
    """Admin game registry.

    POST  /games                    register a game (returns api_key once)
    GET   /games                    list games
    GET   /games/{game_id}          game detail
    PATCH /games/{game_id}          name / description / status
    DELETE /games/{game_id}         remove the game (its key stops working)
    POST  /games/{game_id}/api-key  rotate the key (returns api_key once)
    """
    raw_game_id = (
        event.get("pathParameters") or {}
    ).get("game_id")

    game_id = (
        validate_game_id(raw_game_id)
        if raw_game_id
        else None
    )

    resource = event.get("resource") or event.get("path") or ""

    if method == "POST" and not game_id:
        game = create_game(
            validate_game_create(parse_body(event)),
            created_by=claims.get("sub"),
        )

        return response(201, game)

    if method == "GET" and not game_id:
        return response(200, list_games())

    if method == "GET" and game_id:
        return response(200, get_game(game_id))

    if method == "PATCH" and game_id:
        return response(
            200,
            update_game(
                game_id,
                validate_game_update(parse_body(event)),
            ),
        )

    if (
        method == "DELETE"
        and game_id
        and not resource.rstrip("/").endswith("/api-key")
    ):
        return response(200, delete_game(game_id))

    if (
        method == "POST"
        and game_id
        and resource.rstrip("/").endswith("/api-key")
    ):
        return response(200, rotate_api_key(game_id))

    return error_response(
        404,
        "NOT_FOUND",
        "Endpoint not found.",
    )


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
        if is_games_path(event):
            return handle_games(event, method, claims)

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
                    "needs_review": (
                        result["needs_review"]
                    ),
                    "manually_modified": True,
                    "revision": result["revision"],
                    "category_review": result.get("category_review"),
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

    except GameNotFound:
        return error_response(
            404,
            "GAME_NOT_FOUND",
            "Game does not exist.",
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

