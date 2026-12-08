"""
POST /payouts/{id}/review и GET /payouts/{id}: захват заявки и общая
логика решения (D-005), корректные коды ответов (A1, A4, A5).
"""
from app import api, worker
from conftest import APPROVE, REJECT, submit_via_api, verdict


# --- A4: неизвестный id --------------------------------------------------------


def test_get_unknown_payout_is_404(client):
    assert client.get("/payouts/pay-404").status_code == 404


def test_review_unknown_payout_is_404(client, fake_llm):
    assert client.post("/payouts/pay-404/review").status_code == 404
    assert fake_llm.call_count == 0


# --- A1: нельзя перерешить ----------------------------------------------------


def test_review_decides_queued_payout(client, fake_llm):
    pid = submit_via_api(client)

    r = client.post(f"/payouts/{pid}/review")

    assert r.status_code == 200
    assert r.json()["state"] == "approved"


def test_second_review_is_409_and_not_double_counted(client, fake_llm):
    pid = submit_via_api(client)
    client.post(f"/payouts/{pid}/review")
    fake_llm.will_return(REJECT)

    r = client.post(f"/payouts/{pid}/review")

    assert r.status_code == 409
    assert client.get(f"/payouts/{pid}").json()["state"] == "approved"
    assert client.get("/stats").json()["approved"] == 1
    assert fake_llm.call_count == 1


def test_rejected_payout_cannot_be_reviewed_into_approval(client, fake_llm):
    pid = submit_via_api(client)
    fake_llm.will_return(REJECT, APPROVE)
    client.post(f"/payouts/{pid}/review")

    r = client.post(f"/payouts/{pid}/review")

    assert r.status_code == 409
    assert client.get(f"/payouts/{pid}").json()["state"] == "rejected"


def test_review_of_payout_being_processed_by_worker_is_409(client, fake_llm):
    pid = submit_via_api(client)
    worker.registry.take_next()  # воркер уже взял её

    assert client.post(f"/payouts/{pid}/review").status_code == 409
    assert fake_llm.call_count == 0


# --- A5: сбой LLM — не 500 и не решение ------------------------------------------


def test_llm_failure_in_review_is_503_and_payout_stays_queued(client, fake_llm):
    pid = submit_via_api(client)
    fake_llm.will_return(TimeoutError("llm timeout"))

    r = client.post(f"/payouts/{pid}/review")

    assert r.status_code == 503
    assert api.registry.find(pid)["state"] == "queued"


def test_invalid_verdict_in_review_is_503_not_approval(client, fake_llm):
    pid = submit_via_api(client)
    fake_llm.will_return(verdict("APPROVE"))

    r = client.post(f"/payouts/{pid}/review")

    assert r.status_code == 503
    assert api.registry.find(pid)["state"] == "queued"


def test_manual_review_via_endpoint(client, fake_llm):
    pid = submit_via_api(client)
    fake_llm.will_return(verdict("manual_review", "сумма в комментарии другая"))

    r = client.post(f"/payouts/{pid}/review")

    assert r.status_code == 200
    assert r.json()["state"] == "manual_review"
