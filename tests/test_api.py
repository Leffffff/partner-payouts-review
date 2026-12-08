from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_submit_payout():
    r = client.post("/payouts", json={
        "partner_id": "p-100", "amount": 250.0,
        "currency": "USD", "raw_text": "за октябрь"})
    assert r.status_code == 200
    assert "payout_id" in r.json()


def test_submit_bulk():
    r = client.post("/payouts/bulk", json={"items": [
        {"partner_id": "p-1", "amount": 10.0, "currency": "USD"},
        {"partner_id": "p-2", "amount": 20.0, "currency": "USD"},
    ]})
    assert r.json()["count"] == 2


def test_stats_present():
    r = client.get("/stats")
    assert r.status_code == 200
    assert "submitted" in r.json()


def test_partner_total_zero():
    r = client.get("/partners/p-unknown/total")
    assert r.json()["approved_total"] == 0
