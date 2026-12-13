"""Game registry: one row per connected game (afterplay-games table, key game_id).

A game gets a game_id and an API key at registration. Only the SHA-256 of the
key is stored; the key itself is returned once (registration or rotation).
Feedback sent by a game is stored with project_id = game_id.
"""

import hashlib
import os
import re
import secrets

from datetime import datetime, timezone

import boto3

from boto3.dynamodb.conditions import Attr
from botocore.exceptions import ClientError

from feedback_repository import convert_value


GAMES_TABLE_NAME = os.getenv(
    "GAMES_TABLE_NAME",
    "afterplay-games",
)

GAME_ID_PATTERN = re.compile(r"^game_[0-9a-f]{16}$")
API_KEY_PREFIX = "apk_"

table = boto3.resource(
    "dynamodb"
).Table(GAMES_TABLE_NAME)


class GameNotFound(Exception):
    pass


def now_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(
        api_key.encode("utf-8")
    ).hexdigest()


def new_api_key() -> str:
    return API_KEY_PREFIX + secrets.token_urlsafe(32)


def public_game(item: dict) -> dict:
    return {
        key: value
        for key, value in convert_value(item).items()
        if key != "api_key_hash"
    }


def create_game(data: dict, *, created_by: str | None) -> dict:
    api_key = new_api_key()
    timestamp = now_iso()

    item = {
        "game_id": "game_" + secrets.token_hex(8),
        "name": data["name"],
        "description": data.get("description", ""),
        "status": "active",
        "api_key_hash": hash_api_key(api_key),
        "api_key_hint": api_key[-4:],
        "created_at": timestamp,
        "updated_at": timestamp,
        "created_by": created_by,
    }

    table.put_item(
        Item=item,
        ConditionExpression=Attr("game_id").not_exists(),
    )

    return {
        **public_game(item),
        "api_key": api_key,
    }


def get_game(game_id: str) -> dict:
    item = table.get_item(
        Key={"game_id": game_id},
        ConsistentRead=True,
    ).get("Item")

    if item is None:
        raise GameNotFound()

    return public_game(item)


def list_games() -> dict:
    items = []
    params = {}

    while True:
        response = table.scan(**params)
        items.extend(response.get("Items", []))

        last_key = response.get("LastEvaluatedKey")

        if not last_key:
            break

        params["ExclusiveStartKey"] = last_key

    games = sorted(
        (public_game(item) for item in items),
        key=lambda game: game.get("created_at", ""),
        reverse=True,
    )

    return {
        "items": games,
        "count": len(games),
    }


def _update(game_id: str, values: dict) -> dict:
    values = {**values, "updated_at": now_iso()}

    names = {
        f"#f{index}": key
        for index, key in enumerate(values)
    }

    params = {
        f":v{index}": value
        for index, value in enumerate(values.values())
    }

    try:
        response = table.update_item(
            Key={"game_id": game_id},
            UpdateExpression="SET " + ", ".join(
                f"#f{index} = :v{index}"
                for index in range(len(values))
            ),
            ConditionExpression="attribute_exists(game_id)",
            ExpressionAttributeNames=names,
            ExpressionAttributeValues=params,
            ReturnValues="ALL_NEW",
        )

    except ClientError as exc:
        if (
            exc.response["Error"]["Code"]
            == "ConditionalCheckFailedException"
        ):
            raise GameNotFound() from exc

        raise

    return public_game(response["Attributes"])


def update_game(game_id: str, updates: dict) -> dict:
    return _update(game_id, updates)


def rotate_api_key(game_id: str) -> dict:
    api_key = new_api_key()

    game = _update(
        game_id,
        {
            "api_key_hash": hash_api_key(api_key),
            "api_key_hint": api_key[-4:],
        },
    )

    return {
        **game,
        "api_key": api_key,
    }


def delete_game(game_id: str) -> dict:
    """Remove a game from the registry. Its key stops working at once.

    Feedback already received under this game_id stays in the feedback table.
    """
    try:
        table.delete_item(
            Key={"game_id": game_id},
            ConditionExpression="attribute_exists(game_id)",
        )

    except ClientError as exc:
        if (
            exc.response["Error"]["Code"]
            == "ConditionalCheckFailedException"
        ):
            raise GameNotFound() from exc

        raise

    return {
        "game_id": game_id,
        "deleted": True,
    }
