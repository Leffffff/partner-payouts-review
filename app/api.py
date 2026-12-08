"""
HTTP API регистра выплат.

Обработчики, которые только работают с хранилищем, объявлены через `def`:
FastAPI выполняет их в пуле потоков, и синхронный SQLite не блокирует
event loop (D-009). У каждого потока своё соединение (D-019).
"""
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import processing, reviewer
from .registry import (
    IdempotencyConflict,
    InvalidTransition,
    NewPayout,
    PayoutNotFound,
    PayoutRegistry,
)
from .schemas import (  # noqa: F401 — константы реэкспортируются для тестов
    BULK_MAX_ITEMS,
    MAX_IDEMPOTENCY_KEY,
    MAX_RAW_TEXT,
    BulkRequest,
    SubmitRequest,
)

logger = logging.getLogger(__name__)
registry = PayoutRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not reviewer.API_KEY:
        logger.warning("LLM_API_KEY is not set: /review will answer 503")
    yield
    await reviewer.aclose()  # V4: клиент LLM закрывается явно


app = FastAPI(title="Partner Payouts", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def _validation_error(_request, exc: RequestValidationError) -> JSONResponse:
    """422 без эха входных данных (D-024).

    Стандартный ответ FastAPI включает поле `input` с присланным значением.
    Для `NaN`/`Infinity` его нельзя сериализовать в JSON — обработчик ошибки
    сам падал с 500. Заодно не возвращаем клиенту присланный текст.
    """
    errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


def _conflict(exc: IdempotencyConflict) -> HTTPException:
    return HTTPException(
        status_code=409,
        detail="Idempotency-Key %r was already used with different payout data" % str(exc),
    )


@app.post("/payouts")
def submit(
    req: SubmitRequest,
    idempotency_key: Optional[str] = Header(default=None, max_length=MAX_IDEMPOTENCY_KEY),
):
    """Повтор с тем же `Idempotency-Key` возвращает ту же заявку (D-008)."""
    new = NewPayout(req.partner_id, req.amount, req.currency, req.raw_text,
                    idempotency_key)
    try:
        pid = registry.submit_many([new])[0]
    except IdempotencyConflict as exc:
        raise _conflict(exc)
    return {"payout_id": pid}


@app.post("/payouts/bulk")
def submit_bulk(req: BulkRequest):
    """Вся пачка — одной транзакцией: либо все заявки, либо ни одной (A3)."""
    batch = [NewPayout(it.partner_id, it.amount, it.currency, it.raw_text,
                       it.idempotency_key) for it in req.items]
    try:
        ids = registry.submit_many(batch)
    except IdempotencyConflict as exc:
        raise _conflict(exc)
    return {"payout_ids": ids, "count": len(ids)}


@app.get("/payouts/{pid}")
def get_payout(pid: str):
    item = registry.find(pid)
    if item is None:
        raise HTTPException(status_code=404, detail="payout not found")
    return {
        "id": item["id"],
        "state": item["state"],
        "verdict": item["verdict"],
        "tries": item["tries"],
        "notes": item["notes"],
    }


@app.post("/payouts/{pid}/review")
async def review_now(pid: str):
    """Проверить заявку синхронно, минуя очередь воркера (D-005).

    Только заявку в `queued`: она атомарно захватывается, как воркером,
    поэтому решённую или уже обрабатываемую заявку перерешить нельзя (A1).
    Решение применяет та же функция, что и в воркере.

    `async`, потому что ждёт LLM; короткие операции SQLite выполняются
    прямо в цикле событий — как и в воркере (D-023).
    """
    try:
        item = registry.claim(pid)
    except PayoutNotFound:
        raise HTTPException(status_code=404, detail="payout not found")
    except InvalidTransition:
        raise HTTPException(status_code=409, detail="payout is not queued")

    result = await processing.process(registry, item)

    if result.will_retry:
        # Модель недоступна или ответила не по схеме: решения нет. Заявка
        # остаётся в очереди, воркер повторит (A5).
        raise HTTPException(
            status_code=503,
            detail={"state": result.state, "error": "reviewer unavailable, payout re-queued"},
        )
    return {"state": result.state, "verdict": result.verdict}


@app.get("/partners/{partner_id}/total")
def partner_total(partner_id: str):
    """Одобренные суммы без смешивания валют (R7): `approved_total` — в USD,
    остальные валюты — отдельно в `approved_by_currency`."""
    return {
        "partner_id": partner_id,
        "approved_total": registry.totals_by_partner(partner_id, "USD"),
        "currency": "USD",
        "approved_by_currency": registry.approved_by_currency(partner_id),
    }


@app.get("/stats")
def stats():
    return {**registry.counters(), "queued": registry.queued_total()}


@app.get("/health")
def health():
    return {"status": "ok"}
