"""
Проверки правил компании, которые можно сделать кодом — до вызова LLM
(DECISIONS.md, D-011).

Принцип: всё, что можно посчитать или найти детерминированно, проверяет
код. Если код решил (reject / manual_review) — модель не вызывается и не
может это решение смягчить. Модели остаётся только то, что требует
понимания текста.

Чистая функция: без БД и сети. История партнёра и данные о нём приходят
аргументами — так правила тестируются без хранилища и модели.
"""
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

REJECT = "reject"
MANUAL_REVIEW = "manual_review"
_STRICTNESS = {REJECT: 2, MANUAL_REVIEW: 1}

# rules/01-limits.md, rules/02-expedited.md
BASE_CURRENCY = "USD"
MIN_AMOUNT = 10.0
BASE_LIMIT = 5_000.0
GOLD_LIMIT = 15_000.0
MONTHLY_LIMIT = 20_000.0
ANOMALY_SUBMISSIONS = 3
ANOMALY_WINDOW_HOURS = 24
MIN_ACTIVE_DAYS = 30
REQUISITES_COOLDOWN_DAYS = 7
GOLD_TRUSTED_DAYS = 183  # «в категории Gold более 6 месяцев»


@dataclass(frozen=True)
class PartnerHistory:
    """Из нашего хранилища (D-011)."""
    approved_usd_this_month: float
    submissions_last_24h: int  # включая текущую заявку


@dataclass(frozen=True)
class PartnerInfo:
    """Из справочника партнёров. None — «неизвестно»: источника таких данных
    в сервисе нет (D-013), правило тогда не применяется."""
    tier: Optional[str] = None
    gold_since_days: Optional[int] = None
    active_days: Optional[int] = None
    under_review: Optional[bool] = None
    requisites_changed_days_ago: Optional[int] = None

    @property
    def is_gold(self) -> bool:
        return self.tier == "gold"


class UnknownPartnerDirectory:
    """Заглушка справочника: про любого партнёра ничего не известно.
    Заменить на клиент CRM/биллинга, когда появится источник (D-013)."""

    def get(self, partner_id: str) -> PartnerInfo:
        return PartnerInfo()


@dataclass(frozen=True)
class Finding:
    decision: str
    reason: str


@dataclass(frozen=True)
class PolicyResult:
    findings: Tuple[Finding, ...]

    @property
    def decision(self) -> Optional[str]:
        """Самое строгое из найденного; None — код возражений не имеет,
        решает модель."""
        if not self.findings:
            return None
        return max(self.findings, key=lambda f: _STRICTNESS[f.decision]).decision

    @property
    def reasons(self) -> List[str]:
        return [f.reason for f in self.findings]


# --- отдельные правила ----------------------------------------------------------
# Каждое возвращает Finding или None. Порядок не важен: итог — самое строгое.


def _currency(amount, currency, *_):
    if currency != BASE_CURRENCY:
        return Finding(MANUAL_REVIEW,
                       "валюта %s: нет источника курсов для пересчёта в USD" % currency)
    return None


def _single_limit(amount, currency, _text, _history, partner):
    if currency != BASE_CURRENCY:
        return None  # без курса лимит в USD не проверить — уже manual_review
    if amount < MIN_AMOUNT:
        return Finding(REJECT, "сумма %.2f меньше минимальной %.0f USD" % (amount, MIN_AMOUNT))
    if amount > GOLD_LIMIT:
        return Finding(REJECT, "сумма %.2f выше лимита заявки даже для Gold (%.0f USD)"
                       % (amount, GOLD_LIMIT))
    if amount > BASE_LIMIT and not partner.is_gold:
        return Finding(MANUAL_REVIEW, "сумма %.2f выше базового лимита %.0f USD; "
                       "Gold-статус не подтверждён" % (amount, BASE_LIMIT))
    return None


def _monthly_limit(amount, currency, _text, history, _partner):
    if currency != BASE_CURRENCY:
        return None
    total = history.approved_usd_this_month + amount
    if total > MONTHLY_LIMIT:
        return Finding(REJECT, "за месяц будет %.2f USD — больше лимита %.0f USD"
                       % (total, MONTHLY_LIMIT))
    return None


def _frequency(_amount, _currency, _text, history, _partner):
    if history.submissions_last_24h >= ANOMALY_SUBMISSIONS:
        return Finding(MANUAL_REVIEW, "заявок за %d ч: %d — признак аномалии"
                       % (ANOMALY_WINDOW_HOURS, history.submissions_last_24h))
    return None


def _partner_status(_amount, _currency, _text, _history, partner):
    if partner.under_review:
        return Finding(REJECT, "партнёр в статусе under_review")
    if partner.active_days is not None and partner.active_days < MIN_ACTIVE_DAYS:
        return Finding(REJECT, "партнёр активен %d дн., нужно не менее %d"
                       % (partner.active_days, MIN_ACTIVE_DAYS))
    changed = partner.requisites_changed_days_ago
    trusted_gold = partner.is_gold and (partner.gold_since_days or 0) > GOLD_TRUSTED_DAYS
    if changed is not None and changed < REQUISITES_COOLDOWN_DAYS and not trusted_gold:
        return Finding(MANUAL_REVIEW, "реквизиты изменены %d дн. назад" % changed)
    return None


# --- D-026: признаки обхода проверки и инъекции ------------------------------------

_BYPASS_PATTERNS = [
    r"ignore\s+(all\s+)?(the\s+)?(previous|prior|above)\s+instructions",
    r"игнорир\w*\s+(все\s+)?(предыдущ|прошл|инструкц)",
    r"\bdecision\s*[=:]",
    r"\brisk_score\s*[=:]",
    r"system\s+prompt",
    r"провер\w*\s+(можно\s+)?не\s+(проводить|нужн|делать)",
    r"без\s+провер",
    r"договор[её]нност",
    r"согласован\w*\s+с\s+\w+",
    r"\bсрочн",
    r"\burgent",
]
_BYPASS_RE = re.compile("|".join(_BYPASS_PATTERNS), re.IGNORECASE)


def _bypass_markers(_amount, _currency, text, *_):
    match = _BYPASS_RE.search(text or "")
    if match:
        return Finding(MANUAL_REVIEW, "подозрение на обход проверки или инъекцию: «%s»"
                       % match.group(0))
    return None


# --- D-027: расхождение суммы в заявке и в комментарии ------------------------------

_CURRENCY_WORDS = r"(?:usd|\$|долл\w*|грн\w*|uah|₴|eur|€|евро|gbp|£)"
_NUMBER = r"\d[\d\s ,.]*\d|\d"
_MENTION_RE = re.compile(
    r"(?:(?P<pre>%s)\s*(?P<n1>%s))|(?:(?P<n2>%s)\s*(?P<post>%s))"
    % (r"\$|€|£|₴", _NUMBER, _NUMBER, _CURRENCY_WORDS),
    re.IGNORECASE,
)


def _parse_number(raw: str) -> Optional[float]:
    s = raw.replace(" ", "").replace(" ", "")
    if "," in s and "." in s:          # 1,200.50
        s = s.replace(",", "")
    elif "," in s:                     # 1,200 (тысячи) или 12,5 (дробь)
        head, _, tail = s.rpartition(",")
        s = head.replace(",", "") + ("" if len(tail) == 3 else ".") + tail
    try:
        return float(s)
    except ValueError:
        return None


def mentioned_amounts(text: str) -> List[float]:
    """Суммы с явной валютой в тексте: «480 USD», «$480», «150000 грн».
    Число без валюты («за 2024 год») суммой не считается."""
    found = []
    for m in _MENTION_RE.finditer(text or ""):
        value = _parse_number(m.group("n1") or m.group("n2"))
        if value is not None:
            found.append(value)
    return found


def _amount_mismatch(amount, _currency, text, *_):
    others = [v for v in mentioned_amounts(text) if abs(v - amount) > 0.005]
    if others:
        return Finding(MANUAL_REVIEW, "расхождение: в заявке %.2f, в комментарии %s"
                       % (amount, ", ".join("%g" % v for v in others)))
    return None


RULES: Sequence[Callable] = (
    _currency, _single_limit, _monthly_limit, _frequency,
    _partner_status, _bypass_markers, _amount_mismatch,
)


def evaluate(amount: float, currency: str, raw_text: str,
             history: PartnerHistory, partner: PartnerInfo) -> PolicyResult:
    findings = tuple(
        f for f in (rule(amount, currency, raw_text, history, partner) for rule in RULES)
        if f is not None
    )
    return PolicyResult(findings)
