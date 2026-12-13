import logging
import time

from datetime import datetime, timezone

from botocore.exceptions import BotoCoreError, ClientError

from config import (
    PROJECT_ID,
    MODEL_VERSION,
    PIPELINE_VERSION,
    EMBEDDING_MODEL,
    CLASSIFIER_MODEL,
    ENABLE_SIMILARITY_SEARCH,
)

from schemas import AnalysisRequest

from core.preprocessor import preprocess

from repositories.feedback_repository import (
    feedback_repository,
)


logger = logging.getLogger(__name__)


class RequestConflictError(Exception):
    pass


def game_context(request: AnalysisRequest) -> dict | None:
    if request.context is None:
        return None

    return request.context.model_dump(exclude_none=True) or None


class AnalysisService:
    def __init__(self):
        self.repository = feedback_repository

    def check_existing(
        self,
        request_id: str,
        input_hash: str,
        project_id: str = PROJECT_ID,
    ) -> dict | None:

        existing = self.repository.get(request_id)

        if existing is None:
            return None

        if (
            existing.get("project_id") != project_id
            or existing.get("input_hash") != input_hash
        ):
            raise RequestConflictError(
                "request_id already exists"
            )

        return existing

    def load_candidates(self, project_id: str = PROJECT_ID) -> list[dict] | None:
        """Recent stored feedback for similar-report search.
        Similarity is optional: a failure here must not fail the analysis."""

        if not ENABLE_SIMILARITY_SEARCH:
            return None

        try:
            return self.repository.get_recent_feedback(project_id)
        except Exception as exc:
            logger.warning(
                "similarity candidates unavailable type=%s",
                type(exc).__name__,
            )
            return None

    def analyze(
        self,
        request: AnalysisRequest,
        project_id: str = PROJECT_ID,
    ) -> dict:

        request_id = str(request.request_id)

        masked_text, input_hash = preprocess(
            request.input
        )

        existing = self.check_existing(
            request_id,
            input_hash,
            project_id,
        )

        if existing is not None:
            return existing

        return self.run_analysis(
            request_id,
            masked_text,
            input_hash,
            project_id=project_id,
            game_context=game_context(request),
        )

    def submit(self, request: AnalysisRequest, project_id: str = PROJECT_ID) -> dict:
        request_id = str(request.request_id)
        masked_text, input_hash = preprocess(request.input)
        submitted_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        # Without a sort key, pending jobs stay out of the feedback list index.
        record = {
            "request_id": request_id,
            "project_id": project_id,
            "input": masked_text,
            "input_hash": input_hash,
            "status": "submitted",
            "submitted_at": submitted_at,
        }
        context = game_context(request)
        if context:
            record["game_context"] = context
        if self.repository.save(record):
            return record

        existing = self.check_existing(request_id, input_hash, project_id)
        if existing is None:
            raise RuntimeError("Conditional submission failed")
        return existing

    def process_submission(self, request_id: str) -> dict | None:
        record = self.repository.get(request_id)
        if not record or not record.get("project_id") or record.get("status") != "submitted":
            return None

        try:
            return self.run_analysis(
                request_id,
                record["input"],
                record["input_hash"],
                submitted_at=record["submitted_at"],
                project_id=record["project_id"],
                game_context=record.get("game_context"),
            )
        except (BotoCoreError, ClientError):
            raise
        except Exception as exc:
            logger.error("Submitted analysis failed request_id=%s type=%s", request_id, type(exc).__name__)
            failed = {
                **record,
                "status": "failed",
                "error": {"code": "INFERENCE_ERROR", "message": "Feedback analysis failed.", "retryable": False},
            }
            if self.repository.save(failed, from_submission=True):
                return failed
            return None

    def run_analysis(
        self,
        request_id: str,
        masked_text: str,
        input_hash: str,
        *,
        submitted_at: str | None = None,
        project_id: str = PROJECT_ID,
        game_context: dict | None = None,
    ) -> dict:
        from core import e5_engine

        start = time.perf_counter()
        candidates = self.load_candidates(project_id)

        inference_start = time.perf_counter()

        out = e5_engine.analyze(masked_text, candidates)

        inference_ms = round(
            (time.perf_counter() - inference_start)
            * 1000
        )

        # Evidence must be a verbatim span of the stored (masked) input.
        evidence = out["evidence"]
        needs_review = bool(out["needs_review"])

        if not evidence or evidence not in masked_text:
            evidence = ""
            needs_review = True

        summary = out["summary"].strip() or masked_text[:300]

        similar = [
            {
                "request_id": item["id"],
                "similarity": item["similarity"],
                "category": item["category"],
                "summary": (item.get("text") or "")[:300],
            }
            for item in out.get("similar_feedback", [])
        ]

        created_at = datetime.now(
            timezone.utc
        ).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z")

        record = {
            "request_id": request_id,
            "project_id": project_id,
            "input": masked_text,
            "input_hash": input_hash,
            "status": "completed",

            "category": out["category"],
            "category_confidence": out["category_confidence"],
            "category_probabilities": out["category_probabilities"],
            "keywords": out["keywords"],
            "summary": summary,
            "evidence": evidence,
            "needs_review": needs_review,
            "embedding_b64": out["embedding_b64"],

            "original_prediction": {
                "category": out["category"],
                "category_confidence": out["category_confidence"],
            },

            "manually_modified": False,
            "revision": 1,

            "model_version": MODEL_VERSION,
            "embedding_model": EMBEDDING_MODEL,
            "classifier_model": CLASSIFIER_MODEL,
            "pipeline_version": PIPELINE_VERSION,

            "created_at": created_at,
            "updated_at": created_at,
            "created_sort_key": (
                f"{created_at}#{request_id}"
            ),

            "similar_feedback": similar,
        }

        record["latency_ms"] = round(
            (time.perf_counter() - start) * 1000
        )

        if submitted_at is not None:
            record["submitted_at"] = submitted_at

        if game_context:
            record["game_context"] = game_context

        saved = self.repository.save(record, from_submission=submitted_at is not None)

        if not saved:
            existing = self.check_existing(
                request_id,
                input_hash,
                project_id,
            )

            if existing is None:
                raise RuntimeError(
                    "Conditional write failed"
                )

            return existing

        logger.info(
            "inference_completed "
            "request_id=%s "
            "inference_ms=%s "
            "total_ms=%s "
            "needs_review=%s",
            request_id,
            inference_ms,
            record["latency_ms"],
            record["needs_review"],
        )

        return record


analysis_service = AnalysisService()
