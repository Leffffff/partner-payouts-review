"""
Схемы входящих запросов — граница API (DECISIONS.md, D-006, D-007, D-008).

До хранилища и до LLM не доходит заявка, которую можно отбросить без
модели: некорректные данные — это 422, а не вопрос «правил».
"""
import os
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator
from typing_extensions import Annotated

MAX_RAW_TEXT = 2000
BULK_MAX_ITEMS = 100
MAX_IDEMPOTENCY_KEY = 128

# Белый список валют (D-007). Курсов в сервисе нет: заявки не в USD
# принимаются, но решает по ним человек (проверка в коде, шаг 4).
SUPPORTED_CURRENCIES = frozenset(
    c.strip() for c in os.getenv("PAYOUTS_CURRENCIES", "USD,EUR,GBP,UAH").split(",")
    if c.strip()
)

PartnerId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
IdempotencyKey = Annotated[str, StringConstraints(min_length=1, max_length=MAX_IDEMPOTENCY_KEY)]

# Готовое тело запроса в /docs (D-036).
EXAMPLE_PAYOUT = {"partner_id": "p-1001", "amount": 1200.0, "currency": "USD",
                  "raw_text": "Выплата за октябрь, 1200 USD по договору."}


class SubmitRequest(BaseModel):
    # Лишние поля (например, `case` в data/sample_payouts.json) игнорируются.
    model_config = ConfigDict(extra="ignore", frozen=True,
                              json_schema_extra={"examples": [EXAMPLE_PAYOUT]})

    partner_id: PartnerId
    # > 0 и конечное: NaN/Infinity проходят любое сравнение как False и
    # обошли бы проверку лимита (A2).
    amount: float = Field(gt=0, allow_inf_nan=False)
    currency: str
    raw_text: str = Field(default="", max_length=MAX_RAW_TEXT)

    @field_validator("currency")
    @classmethod
    def _supported_currency(cls, value: str) -> str:
        if value not in SUPPORTED_CURRENCIES:
            raise ValueError("unsupported currency; allowed: %s"
                             % ", ".join(sorted(SUPPORTED_CURRENCIES)))
        return value


class BulkItem(SubmitRequest):
    idempotency_key: Optional[IdempotencyKey] = None


class BulkRequest(BaseModel):
    model_config = ConfigDict(
        frozen=True, json_schema_extra={"examples": [{"items": [EXAMPLE_PAYOUT]}]})

    # Невалидный элемент → 422 для всей пачки ДО записи (A3).
    items: List[BulkItem] = Field(min_length=1, max_length=BULK_MAX_ITEMS)
