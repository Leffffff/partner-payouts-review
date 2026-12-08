"""
Фоновый обработчик очереди выплат.

Запуск: python -m app.worker
"""
import asyncio

from .registry import PayoutRegistry
from . import reviewer

registry = PayoutRegistry()

PARALLEL = 10


async def handle(item: dict):
    try:
        verdict = await reviewer.review(
            item["partner_id"], item["amount"], item["currency"], item["raw_text"])
        if verdict["decision"] == "approve":
            registry.approve(item["id"], verdict)
        else:
            registry.reject(item["id"], verdict["reason"])
        print("processed", item["id"], verdict["decision"])
    except Exception as e:
        registry.reject(item["id"], str(e))
        print("error", item["id"], e)


async def run():
    while True:
        batch = []
        for _ in range(PARALLEL):
            item = registry.take_next()
            if item:
                batch.append(handle(item))
        if batch:
            await asyncio.gather(*batch)
        else:
            await asyncio.sleep(0.1)


if __name__ == "__main__":
    asyncio.run(run())
