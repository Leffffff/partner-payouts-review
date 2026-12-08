"""
Общая обвязка тестов.

- Каждый тест получает свой пустой файл БД.
- api и worker получают ДВА РАЗНЫХ объекта PayoutRegistry на одном файле —
  это модель двух процессов (DECISIONS.md, D-015).
- Часы управляемые: тесты аренды и пауз не спят по-настоящему.
"""
import pytest

from app import api, worker
from app.registry import PayoutRegistry


class FakeClock:
    """Управляемые часы: clock() — текущее время, clock.advance(s) — сдвиг."""

    def __init__(self, start: float = 1_700_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def db_path(tmp_path) -> str:
    return str(tmp_path / "payouts.db")


@pytest.fixture
def make_registry(db_path, clock):
    """Фабрика: каждый вызов — новый объект («процесс») на том же файле."""
    created = []

    def _make() -> PayoutRegistry:
        reg = PayoutRegistry(db_path, clock=clock)
        created.append(reg)
        return reg

    yield _make
    for reg in created:
        reg.close()


@pytest.fixture
def registry(make_registry) -> PayoutRegistry:
    return make_registry()


@pytest.fixture(autouse=True)
def isolated_app_registries(monkeypatch, make_registry):
    """api и worker — два разных объекта на одном файле, как два процесса.
    Заодно тесты никогда не трогают payouts.db в корне проекта."""
    api_registry = make_registry()
    worker_registry = make_registry()
    monkeypatch.setattr(api, "registry", api_registry)
    monkeypatch.setattr(worker, "registry", worker_registry)
    return api_registry, worker_registry


# --- Поддельная LLM ----------------------------------------------------------


def verdict(decision: str, reason: str = "тест", risk: float = 0.1) -> dict:
    return {"decision": decision, "reason": reason,
            "risk_score": risk, "rule_violations": []}


APPROVE = verdict("approve", "ok")
REJECT = verdict("reject", "нарушено правило")
MANUAL = verdict("manual_review", "нужен человек")


class FakeReviewer:
    """Подмена reviewer.review. Ключ API не нужен.

    - will_return(*ответы): каждый вызов берёт следующий ответ; dict
      возвращается как вердикт, исключение — выбрасывается. Когда ответы
      кончились — default.
    - handler: async-функция (partner_id, amount, currency, raw_text) для
      тестов, где ответ зависит от заявки или должен «зависнуть».
    - calls / call_count: сколько раз и о чём «спросили модель».
    """

    def __init__(self, default=None):
        self._script = []
        self._default = default if default is not None else APPROVE
        self.handler = None
        self.calls = []

    def will_return(self, *responses):
        self._script.extend(responses)
        return self

    async def review(self, partner_id, amount, currency, raw_text):
        self.calls.append({"partner_id": partner_id, "amount": amount,
                           "currency": currency, "raw_text": raw_text})
        if self.handler is not None:
            return await self.handler(partner_id, amount, currency, raw_text)
        response = self._script.pop(0) if self._script else self._default
        if isinstance(response, BaseException):
            raise response
        return dict(response)

    @property
    def call_count(self) -> int:
        return len(self.calls)


@pytest.fixture
def fake_llm(monkeypatch) -> FakeReviewer:
    from app import reviewer
    fake = FakeReviewer()
    monkeypatch.setattr(reviewer, "review", fake.review)
    return fake


@pytest.fixture
def client():
    """Необработанное исключение → HTTP 500, как увидит клиент в проде."""
    from fastapi.testclient import TestClient
    return TestClient(api.app, raise_server_exceptions=False)


def submit_via_api(client, partner_id="p-1", amount=100.0, currency="USD",
                   raw_text="") -> str:
    r = client.post("/payouts", json={"partner_id": partner_id, "amount": amount,
                                      "currency": currency, "raw_text": raw_text})
    assert r.status_code == 200, r.text
    return r.json()["payout_id"]
