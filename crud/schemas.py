
import os
import re

from uuid import UUID


CATEGORIES = {
    "bug_report",
    "feature_request",
    "praise",
    "other",
}

DEFAULT_PROJECT_ID = os.getenv("PROJECT_ID", "AFTERPLAY")
GAME_ID_PATTERN = re.compile(r"^game_[0-9a-f]{16}$")
GAME_STATUSES = {"active", "disabled"}


def validate_game_id(value: str) -> str:
    if not isinstance(value, str) or not GAME_ID_PATTERN.match(value):
        raise ValueError("Invalid game_id")

    return value


def _text(body, field, max_length, required=False):
    value = body.get(field)

    if value is None and not required:
        return None

    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")

    value = value.strip()

    if required and not value:
        raise ValueError(f"{field} must not be empty")

    if len(value) > max_length:
        raise ValueError(f"{field} is too long")

    return value


def validate_game_create(body: dict) -> dict:
    if set(body) - {"name", "description"}:
        raise ValueError("Unsupported game fields")

    game = {"name": _text(body, "name", 100, required=True)}

    description = _text(body, "description", 500)

    if description is not None:
        game["description"] = description

    return game


def validate_game_update(body: dict) -> dict:
    if set(body) - {"name", "description", "status"}:
        raise ValueError("Unsupported game fields")

    updates = {}

    if "name" in body:
        updates["name"] = _text(body, "name", 100, required=True)

    if "description" in body:
        updates["description"] = _text(body, "description", 500, required=True) if body["description"] else ""

    if "status" in body:
        if body["status"] not in GAME_STATUSES:
            raise ValueError("Invalid status")

        updates["status"] = body["status"]

    if not updates:
        raise ValueError("No fields to update")

    return updates


def validate_request_id(value: str) -> str:
    parsed = UUID(value)

    if parsed.version != 4:
        raise ValueError(
            "request_id must be UUID v4"
        )

    return str(parsed)


def validate_filters(params: dict) -> dict:
    category = params.get("category")
    keyword = params.get("keyword")
    needs_review = params.get("needs_review")
    cursor = params.get("cursor")
    sort = params.get("sort", "desc")

    limit = int(params.get("limit", 20))

    if not 1 <= limit <= 100:
        raise ValueError(
            "limit must be between 1 and 100"
        )

    if category and category not in CATEGORIES:
        raise ValueError("Invalid category")

    if sort not in {"asc", "desc"}:
        raise ValueError("Invalid sort")

    if keyword and len(keyword) > 100:
        raise ValueError("Keyword is too long")

    if cursor and len(cursor) > 4096:
        raise ValueError("Cursor is too long")

    if needs_review is not None:
        value = needs_review.lower()

        if value not in {"true", "false"}:
            raise ValueError("Invalid needs_review")

        needs_review = value == "true"

    game_id = params.get("game_id")

    if game_id:
        validate_game_id(game_id)
    else:
        game_id = DEFAULT_PROJECT_ID

    filters = {
        "game_id": game_id,
        "category": category,
        "keyword": keyword,
        "needs_review": needs_review,
        "cursor": cursor,
        "limit": limit,
        "sort": sort,
    }

    category_reviewed = params.get("category_reviewed")

    if category_reviewed is not None:
        value = category_reviewed.lower()

        if value not in {"true", "false"}:
            raise ValueError("Invalid category_reviewed")

        filters["category_reviewed"] = value == "true"

    return filters


def validate_update(body: dict) -> dict:
    allowed = {
        "category",
        "needs_review",
        "revision",
    }

    if set(body) - allowed:
        raise ValueError("Unsupported update fields")

    revision = body.get("revision")

    if type(revision) is not int or revision < 1:
        raise ValueError(
            "revision must be a positive integer"
        )

    updates = {}

    if "category" in body:
        if body["category"] not in CATEGORIES:
            raise ValueError("Invalid category")

        updates["category"] = body["category"]

    if "needs_review" in body:
        if type(body["needs_review"]) is not bool:
            raise ValueError("Invalid needs_review")

        updates["needs_review"] = body["needs_review"]

    if not updates:
        raise ValueError("No fields to update")

    return {
        "revision": revision,
        "updates": updates,
    }

