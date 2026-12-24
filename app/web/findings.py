"""Reading a check's stored novelty findings back for display."""

import logging

from app.analysis.llm import NoveltyResult
from app.models import CheckResult

logger = logging.getLogger(__name__)


def stored_findings(check: CheckResult) -> NoveltyResult | None:
    """The findings a check recorded, or None when it has none or they do not parse.

    Callers must never expose ``reasoning``: it is the model's raw
    chain-of-thought, not a finding (AUG-110).
    """
    if not check.llm_response:
        return None
    try:
        return NoveltyResult.model_validate_json(check.llm_response)
    except ValueError:
        logger.warning("Could not parse llm_response for check %s", check.id, exc_info=True)
        return None
