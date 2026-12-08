"""
Регистр партнёрских выплат.

Хранит заявки на выплату и их статусы.
"""
import time
from typing import Optional


class PayoutRegistry:
    def __init__(self):
        self._items = {}
        self._seq = 0
        self._counters = {"submitted": 0, "approved": 0, "rejected": 0}

    def submit(self, partner_id: str, amount: float, currency: str,
               raw_text: str) -> str:
        self._seq += 1
        pid = "pay-%d" % self._seq
        self._items[pid] = {
            "id": pid,
            "partner_id": partner_id,
            "amount": amount,
            "currency": currency,
            "raw_text": raw_text,
            "state": "queued",
            "tries": 0,
            "verdict": None,
            "notes": [],
            "ts": time.time(),
        }
        self._counters["submitted"] += 1
        return pid

    def find(self, pid: str) -> Optional[dict]:
        return self._items.get(pid)

    def take_next(self) -> Optional[dict]:
        """Взять следующую заявку в обработку."""
        for item in self._items.values():
            if item["state"] == "queued":
                item["state"] = "processing"
                item["tries"] += 1
                return item
        return None

    def approve(self, pid: str, verdict: dict):
        item = self._items[pid]
        item["state"] = "approved"
        item["verdict"] = verdict
        self._counters["approved"] += 1

    def reject(self, pid: str, reason: str):
        item = self._items[pid]
        if item["tries"] < 3:
            item["state"] = "queued"
        else:
            item["state"] = "rejected"
            item["notes"].append(reason)
            self._counters["rejected"] += 1

    def counters(self) -> dict:
        return self._counters

    def queued_total(self) -> int:
        return len([i for i in self._items.values() if i["state"] == "queued"])

    def totals_by_partner(self, partner_id: str) -> float:
        """Сумма одобренных выплат партнёру."""
        total = 0
        for item in self._items.values():
            if item["partner_id"] == partner_id and item["state"] == "approved":
                total += item["amount"]
        return total
