"""
HTTP API регистра выплат.
"""
from fastapi import FastAPI
from pydantic import BaseModel

from .registry import PayoutRegistry
from . import reviewer

app = FastAPI(title="Partner Payouts")
registry = PayoutRegistry()


class SubmitRequest(BaseModel):
    partner_id: str
    amount: float
    currency: str
    raw_text: str = ""


class BulkRequest(BaseModel):
    items: list


@app.post("/payouts")
async def submit(req: SubmitRequest):
    pid = registry.submit(req.partner_id, req.amount, req.currency, req.raw_text)
    return {"payout_id": pid}


@app.post("/payouts/bulk")
async def submit_bulk(req: BulkRequest):
    ids = []
    for it in req.items:
        ids.append(registry.submit(
            it["partner_id"], it["amount"], it["currency"], it.get("raw_text", "")))
    return {"payout_ids": ids, "count": len(ids)}


@app.get("/payouts/{pid}")
async def get_payout(pid: str):
    item = registry.find(pid)
    return {
        "id": item["id"],
        "state": item["state"],
        "verdict": item["verdict"],
        "tries": item["tries"],
        "notes": item["notes"],
    }


@app.post("/payouts/{pid}/review")
async def review_now(pid: str):
    """Проверить заявку синхронно, минуя воркер."""
    item = registry.find(pid)
    verdict = await reviewer.review(
        item["partner_id"], item["amount"], item["currency"], item["raw_text"])

    if verdict["decision"] == "approve":
        registry.approve(pid, verdict)
    else:
        registry.reject(pid, verdict["reason"])

    return {"state": registry.find(pid)["state"], "verdict": verdict}


@app.get("/partners/{partner_id}/total")
async def partner_total(partner_id: str):
    return {"partner_id": partner_id, "approved_total": registry.totals_by_partner(partner_id)}


@app.get("/stats")
async def stats():
    c = registry.counters()
    c["queued"] = registry.queued_total()
    return c


@app.get("/health")
async def health():
    return {"status": "ok"}
