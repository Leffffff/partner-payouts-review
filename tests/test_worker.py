"""
Воркер: решения финальны (D-001), сбои повторяются с паузой, пул вместо
пачек и корректная остановка (D-004). LLM подменена FakeReviewer.
"""
import asyncio

import pytest

from app import worker
from app.registry import LEASE_SECONDS, MAX_TRIES
from conftest import APPROVE, MANUAL, REJECT, submit_via_api, verdict


def drain(registry, max_steps=20):
    """Обработать всё, что сейчас доступно в очереди, по одной заявке."""
    async def _drain():
        for _ in range(max_steps):
            item = registry.take_next()
            if item is None:
                return
            await worker.process(registry, item)
    asyncio.run(_drain())


# --- W1: заявка из API доходит до воркера -----------------------------------


def test_payout_from_api_is_processed_by_worker(client, fake_llm):
    pid = submit_via_api(client)

    drain(worker.registry)

    assert client.get(f"/payouts/{pid}").json()["state"] == "approved"
    assert client.get("/stats").json()["approved"] == 1


# --- R1, R2, W2: решение модели финально, спрашиваем один раз -----------------


@pytest.mark.parametrize("answer, state", [
    (APPROVE, "approved"), (REJECT, "rejected"), (MANUAL, "manual_review"),
], ids=["approve", "reject", "manual_review"])
def test_llm_decision_is_final_and_asked_once(fake_llm, answer, state):
    pid = worker.registry.submit("p-1", 4800.0, "USD", "")
    fake_llm.will_return(answer, APPROVE, APPROVE)

    drain(worker.registry)

    assert worker.registry.find(pid)["state"] == state
    assert fake_llm.call_count == 1, "решение модели переспрашивали"


def test_reject_reason_is_saved(fake_llm):
    pid = worker.registry.submit("p-1", 100.0, "USD", "")
    fake_llm.will_return(verdict("reject", "ссылка на договорённость с сотрудником"))

    drain(worker.registry)

    assert worker.registry.find(pid)["notes"] == ["ссылка на договорённость с сотрудником"]


# --- V3, W2, D-014: невалидный ответ — не решение ------------------------------


@pytest.mark.parametrize("bad", [
    verdict("APPROVED!!"),
    {"decision": "approve"},                           # нет reason
    {"decision": "reject", "reason": ""},              # пустой reason
    verdict("approve", risk=7.0),                      # risk_score вне [0, 1]
    "approve",                                         # не объект
], ids=["unknown_decision", "no_reason", "empty_reason", "bad_risk", "not_object"])
def test_invalid_verdict_is_a_failed_attempt_not_a_decision(fake_llm, bad):
    pid = worker.registry.submit("p-1", 100.0, "USD", "")
    fake_llm.will_return(bad)

    drain(worker.registry)

    item = worker.registry.find(pid)
    assert item["state"] == "queued", "невалидный ответ модели принят как решение"
    assert item["notes"], "причина сбоя должна быть записана"


# --- D-001, W5: сбой — повтор с паузой, после MAX_TRIES — к человеку -----------


def test_llm_error_is_retried_after_backoff_then_succeeds(fake_llm, clock):
    pid = worker.registry.submit("p-1", 100.0, "USD", "")
    fake_llm.will_return(TimeoutError("llm timeout"), APPROVE)

    drain(worker.registry)
    assert worker.registry.find(pid)["state"] == "queued"
    assert fake_llm.call_count == 1, "повтор без паузы"

    clock.advance(60)
    drain(worker.registry)
    assert worker.registry.find(pid)["state"] == "approved"


def test_persistent_llm_errors_end_in_manual_review(fake_llm, clock):
    pid = worker.registry.submit("p-1", 100.0, "USD", "")
    fake_llm.will_return(*[ConnectionError("down")] * MAX_TRIES)

    for _ in range(MAX_TRIES):
        drain(worker.registry)
        clock.advance(3600)

    assert worker.registry.find(pid)["state"] == "manual_review"
    assert fake_llm.call_count == MAX_TRIES


# --- W3, W6: отмена обработки возвращает заявку в очередь ----------------------


def test_cancelled_processing_releases_payout(fake_llm):
    pid = worker.registry.submit("p-1", 100.0, "USD", "")

    async def hang(*_):
        await asyncio.sleep(3600)

    fake_llm.handler = hang

    async def scenario():
        item = worker.registry.take_next()
        task = asyncio.create_task(worker.process(worker.registry, item))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    item = worker.registry.find(pid)
    assert item["state"] == "queued", "заявка застряла в processing"
    assert item["tries"] == 0, "отмена не по вине заявки не должна тратить попытку"


# --- W4: медленная заявка не держит остальные ---------------------------------


def test_slow_payout_does_not_block_others(fake_llm, monkeypatch):
    monkeypatch.setattr(worker, "PARALLEL", 2)
    monkeypatch.setattr(worker, "POLL_INTERVAL", 0.01)
    slow = worker.registry.submit("p-slow", 100.0, "USD", "")
    # Разные партнёры: три заявки одного партнёра за сутки — уже правило
    # антифрода (manual_review), а тест не про него.
    fast = [worker.registry.submit("p-fast-%d" % i, 100.0, "USD", "") for i in range(3)]

    async def scenario():
        # События создаются внутри цикла: в Python 3.9 Event привязывается
        # к циклу в момент создания.
        release_slow = asyncio.Event()

        async def handler(partner_id, *_):
            if partner_id == "p-slow":
                await release_slow.wait()
            return dict(APPROVE)

        fake_llm.handler = handler
        stop = asyncio.Event()
        runner = asyncio.create_task(worker.run(worker.registry, stop))
        try:
            async def fast_done():
                while not all(worker.registry.find(p)["state"] == "approved" for p in fast):
                    await asyncio.sleep(0.01)
            await asyncio.wait_for(fast_done(), timeout=2)
        finally:
            release_slow.set()
            stop.set()
            await asyncio.wait_for(runner, timeout=2)

    asyncio.run(scenario())
    assert worker.registry.find(slow)["state"] == "approved"


# --- W6: корректная остановка ---------------------------------------------------


def test_shutdown_waits_for_in_flight_then_releases_the_rest(fake_llm, monkeypatch):
    monkeypatch.setattr(worker, "SHUTDOWN_GRACE_SECONDS", 0.1)
    monkeypatch.setattr(worker, "POLL_INTERVAL", 0.01)
    pid = worker.registry.submit("p-1", 100.0, "USD", "")

    async def scenario():
        started = asyncio.Event()

        async def hang(*_):
            started.set()
            await asyncio.sleep(3600)

        fake_llm.handler = hang
        stop = asyncio.Event()
        runner = asyncio.create_task(worker.run(worker.registry, stop))
        await asyncio.wait_for(started.wait(), timeout=2)
        stop.set()
        await asyncio.wait_for(runner, timeout=2)

    asyncio.run(scenario())

    item = worker.registry.find(pid)
    assert item["state"] == "queued"
    assert item["locked_until"] is None


def test_lease_outlives_llm_timeout():
    """Аренда должна быть дольше любого вызова LLM, иначе заявку возьмёт
    второй воркер, пока первый ещё ждёт ответа (D-004)."""
    from app import reviewer
    assert reviewer.LLM_TIMEOUT_SECONDS < LEASE_SECONDS
