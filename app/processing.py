"""
Обработка одной заявки: проверки в коде → (если код не решил) модель →
применить решение.

Одна функция для воркера и для POST /payouts/{id}/review (DECISIONS.md,
D-005), чтобы правила не разошлись.

Сначала проверяет код (D-011): если `policy` вернула reject или
manual_review, модель не вызывается и смягчить решение не может.

Что считается техническим сбоем (D-001, D-020): всё, что выбросил вызов
модели или проверка её ответа. Граница проведена по коду, а не по типу
исключения: ошибки ниже — в записи решения — это уже наши баги, они не
маскируются под сбой LLM, а всплывают.
"""
import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Tuple

from . import policy, reviewer
from .registry import (
    APPROVED,
    MANUAL_REVIEW,
    QUEUED,
    REJECTED,
    ApprovalCap,
    PayoutRegistry,
)
from .verdict import Verdict, parse_verdict

logger = logging.getLogger(__name__)

MAX_ERROR_TEXT = 500

# Источник данных о партнёрах (D-013). Сейчас — заглушка «ничего не
# известно»; подменяется в тестах и при подключении CRM.
partners = policy.UnknownPartnerDirectory()


@dataclass(frozen=True)
class Result:
    payout_id: str
    state: str                      # итоговое состояние заявки
    verdict: Optional[dict] = None  # вердикт модели, если он был валидным
    error: Optional[str] = None     # причина технического сбоя

    @property
    def decided(self) -> bool:
        return self.state in (APPROVED, REJECTED, MANUAL_REVIEW)

    @property
    def will_retry(self) -> bool:
        return self.state == QUEUED


def _describe(exc: BaseException) -> str:
    return ("%s: %s" % (type(exc).__name__, exc))[:MAX_ERROR_TEXT]


def month_bounds(ts: float) -> Tuple[float, float]:
    """Календарный месяц (UTC), в который попадает момент ts."""
    moment = datetime.fromtimestamp(ts, tz=timezone.utc)
    start = moment.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if start.month == 12:
        end = start.replace(year=start.year + 1, month=1)
    else:
        end = start.replace(month=start.month + 1)
    return start.timestamp(), end.timestamp()


def partner_history(registry: PayoutRegistry, item: dict) -> policy.PartnerHistory:
    """История партнёра на момент ПОДАЧИ заявки (D-028): месяц подачи и
    24 часа до неё. Иначе решение зависело бы от загрузки очереди."""
    start, end = month_bounds(item["ts"])
    window = policy.ANOMALY_WINDOW_HOURS * 3600
    return policy.PartnerHistory(
        approved_usd_this_month=registry.approved_amount_between(
            item["partner_id"], policy.BASE_CURRENCY, start, end),
        submissions_last_24h=registry.submissions_before(
            item["partner_id"], item["ts"] - window, item["seq"]),
    )


def _check(registry: PayoutRegistry, item: dict) -> policy.PolicyResult:
    return policy.evaluate(
        item["amount"], item["currency"], item["raw_text"],
        partner_history(registry, item), partners.get(item["partner_id"]))


def _apply_policy(registry: PayoutRegistry, item: dict,
                  checked: policy.PolicyResult) -> Result:
    pid, lease = item["id"], item["lease"]
    reason = "; ".join(checked.reasons)
    record = {"decision": checked.decision, "reason": reason,
              "source": "policy", "rule_violations": checked.reasons}
    if checked.decision == policy.REJECT:
        registry.reject(pid, lease, reason, record)
    else:
        registry.send_to_manual_review(pid, lease, reason, record)
    logger.info("payout %s decided by policy: %s (%s)", pid, checked.decision, reason)
    return Result(pid, registry.find(pid)["state"], verdict=record)


def _apply_verdict(registry: PayoutRegistry, item: dict, verdict: Verdict) -> Result:
    pid, lease, data = item["id"], item["lease"], verdict.model_dump()
    if verdict.decision == "approve":
        # Пока модель думала, могли одобрить другую заявку партнёра: лимит
        # проверяется ещё раз, в одной транзакции с одобрением (D-035).
        start, end = month_bounds(item["ts"])
        cap = ApprovalCap(policy.BASE_CURRENCY, start, end, policy.MONTHLY_LIMIT)
        if not registry.approve(pid, lease, data, cap=cap):
            # Одобренная сумма только растёт — повторная проверка даст отказ.
            return _apply_policy(registry, item, _check(registry, item))
    elif verdict.decision == "reject":
        registry.reject(pid, lease, verdict.reason, data)
    else:
        registry.send_to_manual_review(pid, lease, verdict.reason, data)

    logger.info("payout %s decided: %s (%s)", pid, verdict.decision, verdict.reason)
    return Result(pid, registry.find(pid)["state"], verdict=data)


async def process(registry: PayoutRegistry, item: dict) -> Result:
    """Обработать заявку, уже взятую в аренду (take_next/claim)."""
    pid, lease = item["id"], item["lease"]

    checked = _check(registry, item)
    if checked.decision is not None:
        return _apply_policy(registry, item, checked)

    try:
        raw = await reviewer.review(
            item["partner_id"], item["amount"], item["currency"], item["raw_text"])
        verdict = parse_verdict(raw)
    except asyncio.CancelledError:
        # Остановка воркера/обрыв запроса: заявка не виновата — вернуть в
        # очередь, не тратя попытку (W3, W6).
        registry.release(pid, lease)
        raise
    except Exception as exc:  # noqa: BLE001 — граница проведена по коду, см. docstring
        error = _describe(exc)
        logger.warning("LLM attempt failed for %s: %s", pid, error, exc_info=True)
        registry.fail_attempt(pid, lease, error)
        return Result(pid, registry.find(pid)["state"], error=error)

    return _apply_verdict(registry, item, verdict)
