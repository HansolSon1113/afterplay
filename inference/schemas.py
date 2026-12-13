
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from config import MAX_INPUT_LENGTH


Category = Literal[
    "bug_report",
    "feature_request",
    "praise",
    "other",
]

class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID

    input: str = Field(
        min_length=1,
        max_length=MAX_INPUT_LENGTH,
    )

    @field_validator("request_id")
    @classmethod
    def validate_uuid(cls, value):
        if value.version != 4:
            raise ValueError("request_id must be UUID v4")
        return value

    @field_validator("input")
    @classmethod
    def validate_input(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Input must not be empty")

        return value


class SimilarFeedback(BaseModel):
    request_id: str
    similarity: float
    category: Category
    summary: str

