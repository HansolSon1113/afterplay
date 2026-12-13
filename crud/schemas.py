
from uuid import UUID


CATEGORIES = {
    "bug_report",
    "feature_request",
    "praise",
    "other",
}

SENTIMENTS = {
    "negative",
    "neutral",
    "positive",
}


def validate_request_id(value: str) -> str:
    parsed = UUID(value)

    if parsed.version != 4:
        raise ValueError(
            "request_id must be UUID v4"
        )

    return str(parsed)


def validate_filters(params: dict) -> dict:
    category = params.get("category")
    sentiment = params.get("sentiment")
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

    if sentiment and sentiment not in SENTIMENTS:
        raise ValueError("Invalid sentiment")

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

    filters = {
        "category": category,
        "sentiment": sentiment,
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
        "sentiment",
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

    if "sentiment" in body:
        if body["sentiment"] not in SENTIMENTS:
            raise ValueError("Invalid sentiment")

        updates["sentiment"] = body["sentiment"]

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

