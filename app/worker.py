"""
Фоновый обработчик очереди выплат.

Запуск: python -m app.worker

- Пул до PARALLEL заявок одновременно: освободился слот — берём следующую
  (W4, D-004). Медленная заявка занимает один слот, а не держит пачку.
- Остановка по SIGTERM/SIGINT: новые заявки не берём, текущим даём
  SHUTDOWN_GRACE_SECONDS, остальные отменяем — они возвращаются в очередь
  (W6). Если процесс убит жёстко, заявку вернёт истечение аренды (R5).
"""
import asyncio
import logging
import signal
from typing import Optional, Set

from . import reviewer
from .processing import process
from .registry import PayoutRegistry

logger = logging.getLogger(__name__)

registry = PayoutRegistry()

PARALLEL = 10
POLL_INTERVAL = 0.5
SHUTDOWN_GRACE_SECONDS = 30.0

__all__ = ["run", "process", "registry"]


async def _process_logged(reg: PayoutRegistry, item: dict) -> None:
    """Неожиданная ошибка (наш баг) не роняет воркер: логируем со
    стектрейсом; заявку вернёт истечение аренды."""
    try:
        await process(reg, item)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("unexpected error while processing %s", item["id"])


def _fill(reg: PayoutRegistry, in_flight: Set[asyncio.Task]) -> None:
    while len(in_flight) < PARALLEL:
        item = reg.take_next()
        if item is None:
            return
        in_flight.add(asyncio.create_task(_process_logged(reg, item)))


async def _wait_for_progress(in_flight: Set[asyncio.Task],
                             stop: asyncio.Event) -> Set[asyncio.Task]:
    """Ждать, пока завершится хотя бы одна задача, придёт сигнал остановки
    или пройдёт POLL_INTERVAL. Вернуть завершённые задачи."""
    stop_waiter = asyncio.create_task(stop.wait())
    try:
        done, _ = await asyncio.wait(
            in_flight | {stop_waiter},
            timeout=POLL_INTERVAL,
            return_when=asyncio.FIRST_COMPLETED,
        )
    finally:
        stop_waiter.cancel()
    return done - {stop_waiter}


async def _shutdown(in_flight: Set[asyncio.Task]) -> None:
    if not in_flight:
        return
    logger.info("stopping: waiting for %d in-flight payouts", len(in_flight))
    _, pending = await asyncio.wait(in_flight, timeout=SHUTDOWN_GRACE_SECONDS)
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    if pending:
        logger.info("released %d unfinished payouts back to the queue", len(pending))


async def run(reg: Optional[PayoutRegistry] = None,
              stop: Optional[asyncio.Event] = None) -> None:
    reg = reg if reg is not None else registry
    stop = stop if stop is not None else asyncio.Event()
    in_flight: Set[asyncio.Task] = set()

    while not stop.is_set():
        _fill(reg, in_flight)
        in_flight -= await _wait_for_progress(in_flight, stop)

    await _shutdown(in_flight)


async def _main() -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    if not reviewer.API_KEY:
        logger.warning("LLM_API_KEY is not set: every LLM call will fail and "
                       "payouts that reach the model will end in manual_review")
    reviewer.load_rules()  # нет правил — падаем при старте, а не на каждой заявке
    logger.info("worker started, parallel=%d", PARALLEL)
    try:
        await run(registry, stop)
    finally:
        await reviewer.aclose()
    logger.info("worker stopped")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(_main())
