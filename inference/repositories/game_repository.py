"""Read-only view of the game registry (afterplay-games) for the ingestion path.
Registration and key rotation live in the CRUD Lambda (crud/game_repository.py)."""

import hashlib
import hmac

import boto3

from config import GAMES_TABLE_NAME


class GameRepository:
    def __init__(self):
        self.table = boto3.resource(
            "dynamodb"
        ).Table(GAMES_TABLE_NAME)

    def get(self, game_id: str) -> dict | None:
        return self.table.get_item(
            Key={"game_id": game_id},
            ConsistentRead=True,
        ).get("Item")

    def authenticate(self, game_id: str, api_key: str | None) -> dict | None:
        """The game if api_key is its current key, else None (unknown game or wrong key)."""
        if not api_key:
            return None

        game = self.get(game_id)

        if game is None:
            return None

        presented = hashlib.sha256(
            api_key.encode("utf-8")
        ).hexdigest()

        if not hmac.compare_digest(
            presented,
            game.get("api_key_hash", ""),
        ):
            return None

        return game


game_repository = GameRepository()
