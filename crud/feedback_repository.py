
import base64
import json
import os

from datetime import datetime, timezone
from decimal import Decimal

import boto3

from boto3.dynamodb.conditions import Key, Attr
from botocore.exceptions import ClientError


TABLE_NAME = os.getenv(
    "TABLE_NAME",
    "afterplay-feedback",
)

PROJECT_ID = os.getenv(
    "PROJECT_ID",
    "AFTERPLAY",
)

INDEX_NAME = "ProjectCreatedAtIndex"

table = boto3.resource(
    "dynamodb"
).Table(TABLE_NAME)


class FeedbackNotFound(Exception):
    pass


class RevisionConflict(Exception):
    pass


def convert_value(value):
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)

        return float(value)

    if isinstance(value, dict):
        return {
            key: convert_value(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            convert_value(item)
            for item in value
        ]

    return value


def encode_cursor(key, filters):
    if not key:
        return None

    scope = {
        name: value
        for name, value in filters.items()
        if name not in {"cursor", "limit"}
    }

    payload = {
        "key": convert_value(key),
        "scope": scope,
    }

    return base64.urlsafe_b64encode(
        json.dumps(
            payload,
            ensure_ascii=False,
        ).encode("utf-8")
    ).decode("ascii")


def decode_cursor(cursor, filters):
    try:
        payload = json.loads(
            base64.urlsafe_b64decode(
                cursor.encode("ascii")
            ).decode("utf-8")
        )

        key = payload["key"]

        scope = {
            name: value
            for name, value in filters.items()
            if name not in {"cursor", "limit"}
        }

        if payload["scope"] != scope:
            raise ValueError("Cursor scope mismatch")

        if set(key) != {
            "request_id",
            "project_id",
            "created_sort_key",
        }:
            raise ValueError("Invalid cursor fields")

        if not all(
            isinstance(value, str)
            for value in key.values()
        ):
            raise ValueError("Invalid cursor values")

        if key["project_id"] != PROJECT_ID:
            raise ValueError("Invalid project")

        return key

    except Exception as exc:
        raise ValueError("Invalid cursor") from exc


def get_feedback(request_id: str) -> dict:
    response = table.get_item(
        Key={"request_id": request_id},
        ConsistentRead=True,
    )

    item = response.get("Item")

    if (
        item is None
        or item.get("project_id") != PROJECT_ID
    ):
        raise FeedbackNotFound()

    return convert_value(item)


def list_feedback(filters: dict) -> dict:
    conditions = []

    if filters["category"]:
        conditions.append(
            Attr("category").eq(
                filters["category"]
            )
        )

    if filters["sentiment"]:
        conditions.append(
            Attr("sentiment").eq(
                filters["sentiment"]
            )
        )

    if filters["keyword"]:
        keyword = filters["keyword"]

        conditions.append(
            Attr("keywords").contains(keyword)
            | Attr("input").contains(keyword)
            | Attr("summary").contains(keyword)
        )

    if filters["needs_review"] is not None:
        conditions.append(
            Attr("needs_review").eq(
                filters["needs_review"]
            )
        )

    category_reviewed = filters.get("category_reviewed")

    if category_reviewed is True:
        conditions.append(Attr("category_review").exists())
    elif category_reviewed is False:
        conditions.append(Attr("category_review").not_exists())

    params = {
        "IndexName": INDEX_NAME,
        "KeyConditionExpression": (
            Key("project_id").eq(PROJECT_ID)
        ),
        "Limit": filters["limit"],
        "ScanIndexForward": (
            filters["sort"] == "asc"
        ),
    }

    if conditions:
        expression = conditions[0]

        for condition in conditions[1:]:
            expression &= condition

        params["FilterExpression"] = expression

    if filters["cursor"]:
        params["ExclusiveStartKey"] = decode_cursor(
            filters["cursor"],
            filters,
        )

    response = table.query(**params)

    items = convert_value(
        response.get("Items", [])
    )

    fields = (
        "request_id",
        "category",
        "sentiment",
        "sentiment_confidence",
        "summary",
        "keywords",
        "needs_review",
        "created_at",
        "updated_at",
        "revision",
        "manually_modified",
    )

    public_items = [
        {
            field: item.get(field)
            for field in fields
        }
        for item in items
    ]

    return {
        "items": public_items,
        "count": len(public_items),
        "next_cursor": encode_cursor(
            response.get("LastEvaluatedKey"),
            filters,
        ),
    }


def update_feedback(
    request_id: str,
    revision: int,
    updates: dict,
    *,
    reviewer_id: str | None = None,
) -> dict:

    names = {
        "#revision": "revision",
        "#project": "project_id",
        "#modified": "manually_modified",
        "#updated_at": "updated_at",
    }

    values = {
        ":expected_revision": revision,
        ":next_revision": revision + 1,
        ":project": PROJECT_ID,
        ":modified": True,
        ":updated_at": datetime.now(
            timezone.utc
        ).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z"),
    }

    expressions = [
        "#revision = :next_revision",
        "#modified = :modified",
        "#updated_at = :updated_at",
    ]

    for index, (key, value) in enumerate(
        updates.items()
    ):
        name = f"#field{index}"
        variable = f":value{index}"

        names[name] = key
        values[variable] = value

        expressions.append(
            f"{name} = {variable}"
        )

    for field in ("category", "sentiment"):
        if field not in updates:
            continue

        review = f"{field}_review"
        confidence = f"{field}_confidence"
        names[f"#{review}"] = review
        names[f"#{confidence}"] = confidence
        values[f":{review}"] = {
            "label": updates[field],
            "reviewed_at": values[":updated_at"],
            "reviewed_by": reviewer_id,
            "revision": revision + 1,
        }
        values[":null"] = None

        expressions.extend([
            f"#{review} = :{review}",
            f"#{confidence} = :null",
        ])

    try:
        response = table.update_item(
            Key={"request_id": request_id},

            UpdateExpression=(
                "SET " + ", ".join(expressions)
            ),

            ConditionExpression=(
                "attribute_exists(request_id)"
                " AND #project = :project"
                " AND #revision = :expected_revision"
            ),

            ExpressionAttributeNames=names,
            ExpressionAttributeValues=values,
            ReturnValues="ALL_NEW",
        )

        return convert_value(
            response["Attributes"]
        )

    except ClientError as exc:
        if (
            exc.response["Error"]["Code"]
            != "ConditionalCheckFailedException"
        ):
            raise

        # Raises FeedbackNotFound if missing
        get_feedback(request_id)

        raise RevisionConflict() from exc

