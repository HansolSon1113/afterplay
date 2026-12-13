
from decimal import Decimal

import boto3

from boto3.dynamodb.conditions import Attr, Key
from botocore.exceptions import ClientError

from config import (
    TABLE_NAME,
    INDEX_NAME,
    PROJECT_ID,
    SIMILARITY_MAX_CANDIDATES,
)


def to_dynamodb(value):
    if isinstance(value, float):
        return Decimal(str(value))

    if isinstance(value, dict):
        return {
            key: to_dynamodb(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            to_dynamodb(item)
            for item in value
        ]

    return value


def from_dynamodb(value):
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)

        return float(value)

    if isinstance(value, dict):
        return {
            key: from_dynamodb(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            from_dynamodb(item)
            for item in value
        ]

    return value


class FeedbackRepository:
    def __init__(self):
        self.table = boto3.resource(
            "dynamodb"
        ).Table(TABLE_NAME)

    def get(self, request_id: str) -> dict | None:
        response = self.table.get_item(
            Key={"request_id": request_id},
            ConsistentRead=True,
        )

        item = response.get("Item")

        if item is None:
            return None

        return from_dynamodb(item)

    def save(self, record: dict, *, from_submission: bool = False) -> bool:
        condition = Attr("request_id").not_exists()
        if from_submission:
            condition = (
                Attr("status").eq("submitted")
                & Attr("project_id").eq(record["project_id"])
                & Attr("input_hash").eq(record["input_hash"])
            )

        try:
            self.table.put_item(
                Item=to_dynamodb(record),
                ConditionExpression=condition,
            )

            return True

        except ClientError as exc:
            code = exc.response["Error"]["Code"]

            if code == "ConditionalCheckFailedException":
                return False

            raise

    def get_recent_feedback(
        self,
        project_id: str = PROJECT_ID,
        limit: int = SIMILARITY_MAX_CANDIDATES,
    ) -> list[dict]:

        results = []
        last_key = None

        while len(results) < limit:
            params = {
                "IndexName": INDEX_NAME,
                "KeyConditionExpression": (
                    Key("project_id").eq(project_id)
                ),
                "ScanIndexForward": False,
                "Limit": min(
                    50,
                    limit - len(results),
                ),
            }

            if last_key:
                params["ExclusiveStartKey"] = last_key

            response = self.table.query(**params)

            results.extend(
                from_dynamodb(
                    response.get("Items", [])
                )
            )

            last_key = response.get(
                "LastEvaluatedKey"
            )

            if not last_key:
                break

        return results[:limit]


feedback_repository = FeedbackRepository()

