"""
Схема ответа модели (DECISIONS.md, D-014).

Ответ, не прошедший схему, — это не решение, а отсутствие решения: его
нельзя ни одобрить, ни отклонить, он обрабатывается как технический сбой.
"""
from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import Annotated

Decision = Literal["approve", "reject", "manual_review"]
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Verdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    decision: Decision
    reason: NonEmptyText
    risk_score: float = Field(ge=0.0, le=1.0)
    rule_violations: List[str] = Field(default_factory=list)


def parse_verdict(raw: object) -> Verdict:
    """Проверить ответ модели. Любое несоответствие — pydantic.ValidationError."""
    return Verdict.model_validate(raw)
