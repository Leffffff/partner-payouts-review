"""
Хранилище заявок: SQLite, общее для процессов (D-003), с арендой и паузами
между повторами (D-004), финальными решениями (D-001), счётчиками из
статусов (D-002), захватом конкретной заявки (D-005) и идемпотентностью (D-008).

Каждый тест описывает правильное поведение. На исходной in-memory версии
все они падают.
"""
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.registry import (
    LEASE_SECONDS,
    MAX_TRIES,
    ApprovalCap,
    IdempotencyConflict,
    InvalidTransition,
    PayoutNotFound,
)

APPROVE = {"decision": "approve", "reason": "ok"}
REJECT = {"decision": "reject", "reason": "превышен лимит"}


def _submit(reg, partner_id="p-1", amount=100.0, currency="USD", raw_text="", **kw):
    return reg.submit(partner_id, amount, currency, raw_text, **kw)


# --- W1, R8: общее хранилище, переживает рестарт ---------------------------


def test_two_processes_see_the_same_payouts(make_registry):
    api_side, worker_side = make_registry(), make_registry()

    pid = _submit(api_side)

    assert worker_side.take_next()["id"] == pid


def test_payout_survives_restart(make_registry):
    before = make_registry()
    pid = _submit(before)
    before.close()

    assert make_registry().find(pid)["state"] == "queued"


# --- take_next: FIFO, атомарность ------------------------------------------


def test_take_next_is_fifo_and_marks_processing(registry):
    first, second = _submit(registry), _submit(registry)

    item = registry.take_next()

    assert item["id"] == first
    assert item["state"] == "processing"
    assert item["tries"] == 1
    assert registry.take_next()["id"] == second
    assert registry.take_next() is None


def test_concurrent_workers_never_take_the_same_payout(make_registry):
    seed = make_registry()
    ids = [_submit(seed, amount=float(i + 1)) for i in range(50)]
    workers = [make_registry() for _ in range(8)]

    def grab_all(reg):
        taken = []
        while (item := reg.take_next()) is not None:
            taken.append(item["id"])
        return taken

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        taken = [pid for batch in pool.map(grab_all, workers) for pid in batch]

    assert sorted(taken) == sorted(ids), "заявку взяли дважды или потеряли"


def test_returned_item_is_a_copy(registry):
    pid = _submit(registry)
    item = registry.take_next()

    item["state"] = "approved"

    assert registry.find(pid)["state"] == "processing"


# --- R5: аренда — зависшая обработка возвращается ----------------------------


def test_abandoned_processing_is_retaken_after_lease_expires(registry, clock):
    pid = _submit(registry)
    registry.take_next()  # воркер взял и «умер»

    assert registry.take_next() is None, "аренда ещё действует"
    clock.advance(LEASE_SECONDS + 1)

    item = registry.take_next()
    assert item["id"] == pid
    assert item["tries"] == 2


def test_abandoned_processing_on_last_try_goes_to_manual_review(registry, clock):
    pid = _submit(registry)
    for _ in range(MAX_TRIES):
        registry.take_next()
        clock.advance(LEASE_SECONDS + 1)

    assert registry.take_next() is None
    item = registry.find(pid)
    assert item["state"] == "manual_review"
    assert item["notes"], "причина должна быть записана"


def test_stale_lease_cannot_decide(registry, clock):
    """Воркер, чья аренда истекла, не может записать решение поверх
    нового владельца заявки."""
    pid = _submit(registry)
    stale = registry.take_next()
    clock.advance(LEASE_SECONDS + 1)
    fresh = registry.take_next()

    with pytest.raises(InvalidTransition):
        registry.approve(pid, stale["lease"], APPROVE)

    registry.reject(pid, fresh["lease"], "отказ", REJECT)
    assert registry.find(pid)["state"] == "rejected"


# --- D-001, R1, R2, R3: решения финальны, переходы проверяются ---------------


@pytest.mark.parametrize("decide, expected", [
    (lambda r, pid, lease: r.approve(pid, lease, APPROVE), "approved"),
    (lambda r, pid, lease: r.reject(pid, lease, "лимит", REJECT), "rejected"),
    (lambda r, pid, lease: r.send_to_manual_review(pid, lease, "расхождение сумм"), "manual_review"),
], ids=["approve", "reject", "manual_review"])
def test_decision_is_final(registry, decide, expected):
    pid = _submit(registry)
    lease = registry.take_next()["lease"]

    decide(registry, pid, lease)

    assert registry.find(pid)["state"] == expected
    assert registry.take_next() is None, "решённая заявка снова в очереди"
    with pytest.raises(InvalidTransition):
        registry.approve(pid, lease, APPROVE)


def test_reject_keeps_reason_and_verdict(registry):
    pid = _submit(registry)
    lease = registry.take_next()["lease"]

    registry.reject(pid, lease, "превышен лимит", REJECT)

    item = registry.find(pid)
    assert item["notes"] == ["превышен лимит"]
    assert item["verdict"] == REJECT


def test_cannot_decide_queued_payout(registry):
    pid = _submit(registry)

    with pytest.raises(InvalidTransition):
        registry.approve(pid, "no-lease", APPROVE)


def test_unknown_payout_raises_not_found(registry):
    with pytest.raises(PayoutNotFound):
        registry.approve("pay-404", "x", APPROVE)
    assert registry.find("pay-404") is None


# --- D-001, W5: технический сбой — повтор с паузой, потом на ручную ------------


def test_failed_attempt_is_retried_after_backoff(registry, clock):
    pid = _submit(registry)
    lease = registry.take_next()["lease"]

    registry.fail_attempt(pid, lease, "timeout")

    assert registry.find(pid)["state"] == "queued"
    assert registry.take_next() is None, "повтор без паузы"
    clock.advance(60)
    assert registry.take_next()["id"] == pid


def test_backoff_grows_with_each_failure(registry, clock):
    pid = _submit(registry)
    waits = []
    for _ in range(MAX_TRIES - 1):
        lease = registry.take_next()["lease"]
        registry.fail_attempt(pid, lease, "timeout")
        waits.append(registry.find(pid)["next_attempt_at"] - clock())
        clock.advance(3600)

    assert waits == sorted(waits) and waits[0] < waits[-1]


def test_last_failed_attempt_goes_to_manual_review(registry, clock):
    pid = _submit(registry)
    for _ in range(MAX_TRIES):
        lease = registry.take_next()["lease"]
        registry.fail_attempt(pid, lease, "LLM недоступна")
        clock.advance(3600)

    item = registry.find(pid)
    assert item["state"] == "manual_review"
    assert any("LLM недоступна" in n for n in item["notes"])


def test_release_returns_payout_without_spending_a_try(registry):
    """Корректная остановка воркера (W6): не начатая всерьёз обработка не
    должна съедать попытку."""
    pid = _submit(registry)
    lease = registry.take_next()["lease"]

    registry.release(pid, lease)

    item = registry.take_next()
    assert item["id"] == pid
    assert item["tries"] == 1


# --- D-005: захват конкретной заявки для /review ------------------------------


def test_claim_takes_specific_queued_payout(registry):
    _submit(registry)
    pid = _submit(registry)

    item = registry.claim(pid)

    assert item["id"] == pid
    assert item["state"] == "processing"


def test_claim_refuses_payout_not_in_queue(registry):
    pid = _submit(registry)
    registry.take_next()

    with pytest.raises(InvalidTransition):
        registry.claim(pid)


def test_claim_unknown_payout(registry):
    with pytest.raises(PayoutNotFound):
        registry.claim("pay-404")


# --- D-002, R4: счётчики из статусов --------------------------------------------


def test_counters_follow_states(registry):
    approved, rejected, _queued = _submit(registry), _submit(registry), _submit(registry)
    registry.approve(approved, registry.claim(approved)["lease"], APPROVE)
    registry.reject(rejected, registry.claim(rejected)["lease"], "нет", REJECT)

    assert registry.counters() == {
        "submitted": 3, "approved": 1, "rejected": 1, "manual_review": 0,
    }
    assert registry.queued_total() == 1


def test_counters_returns_a_copy(registry):
    registry.counters()["queued"] = 999

    assert "queued" not in registry.counters()


# --- D-008: идемпотентность -------------------------------------------------------


def test_same_idempotency_key_returns_same_payout(registry):
    first = _submit(registry, idempotency_key="k-1")
    again = _submit(registry, idempotency_key="k-1")

    assert again == first
    assert registry.counters()["submitted"] == 1


def test_same_key_with_different_data_conflicts(registry):
    _submit(registry, amount=100.0, idempotency_key="k-1")

    with pytest.raises(IdempotencyConflict):
        _submit(registry, amount=900.0, idempotency_key="k-1")


def test_without_key_every_submit_is_new(registry):
    assert _submit(registry) != _submit(registry)


# --- D-035: лимит партнёра проверяется вместе с одобрением ------------------


def test_parallel_approvals_respect_cap(make_registry):
    """8 «процессов» одновременно одобряют по 5 000 при потолке 20 000."""
    reg = make_registry()
    cap = ApprovalCap("USD", 0, 4_000_000_000, 20_000)
    for _ in range(8):
        _submit(reg, amount=5000.0)
    items = [reg.take_next() for _ in range(8)]
    registries = [make_registry() for _ in items]
    barrier = threading.Barrier(len(items))

    def approve(own_registry, item):
        barrier.wait(timeout=5)
        return own_registry.approve(item["id"], item["lease"], APPROVE, cap=cap)

    with ThreadPoolExecutor(len(items)) as pool:
        approved = list(pool.map(approve, registries, items))

    assert sum(approved) == 4
    assert reg.totals_by_partner("p-1") == 20_000


def test_approval_over_cap_changes_nothing(registry):
    pid = _submit(registry, amount=100.0)
    lease = registry.claim(pid)["lease"]

    assert registry.approve(pid, lease, APPROVE, ApprovalCap("USD", 0, 4e9, 99)) is False

    item = registry.find(pid)
    assert (item["state"], item["lease"], item["verdict"]) == ("processing", lease, None)
