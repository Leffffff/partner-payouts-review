"""
Граница API: валидация входа (D-006), валюты (D-007), идемпотентность
(D-008), атомарность bulk (A3).
"""
import json
import pathlib

import pytest

from app import api

VALID = {"partner_id": "p-1001", "amount": 1200.0, "currency": "USD",
         "raw_text": "Выплата за октябрь"}


def post_raw(client, path, body: str, headers=None):
    """Отправить тело как есть — чтобы проверить NaN/Infinity, которые
    стандартный JSON не допускает, а парсер Python принимает."""
    return client.post(path, content=body,
                       headers={"content-type": "application/json", **(headers or {})})


def submitted(client) -> int:
    return client.get("/stats").json()["submitted"]


# --- A2: сумма -------------------------------------------------------------------


@pytest.mark.parametrize("amount", [-500.0, 0.0, -0.01], ids=["negative", "zero", "tiny_negative"])
def test_non_positive_amount_is_422(client, amount):
    r = client.post("/payouts", json={**VALID, "amount": amount})

    assert r.status_code == 422
    assert submitted(client) == 0


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_amount_is_422(client, literal):
    """NaN проходит любое сравнение как False: `NaN > 5000` — False, значит
    проверка лимита его пропустила бы."""
    body = '{"partner_id": "p-1", "amount": %s, "currency": "USD"}' % literal

    assert post_raw(client, "/payouts", body).status_code == 422
    assert submitted(client) == 0


# --- A2, D-007: валюта ---------------------------------------------------------


@pytest.mark.parametrize("currency", ["XYZ", "usd", "", "US Dollar", "BTC"])
def test_unsupported_currency_is_422(client, currency):
    assert client.post("/payouts", json={**VALID, "currency": currency}).status_code == 422


@pytest.mark.parametrize("currency", ["USD", "UAH", "EUR"])
def test_supported_currency_is_accepted(client, currency):
    assert client.post("/payouts", json={**VALID, "currency": currency}).status_code == 200


# --- A2: partner_id и комментарий --------------------------------------------------


@pytest.mark.parametrize("partner_id", ["", " ", "p 1", "p-1; DROP TABLE", "x" * 200])
def test_malformed_partner_id_is_422(client, partner_id):
    assert client.post("/payouts", json={**VALID, "partner_id": partner_id}).status_code == 422


def test_overlong_comment_is_422(client):
    r = client.post("/payouts", json={**VALID, "raw_text": "a" * (api.MAX_RAW_TEXT + 1)})

    assert r.status_code == 422


def test_unknown_fields_are_ignored(client):
    """В data/sample_payouts.json у заявок есть поле `case` — его нельзя
    считать ошибкой."""
    assert client.post("/payouts", json={**VALID, "case": "CASE-01"}).status_code == 200


# --- A3: bulk -------------------------------------------------------------------------


def test_bulk_with_malformed_item_is_422_and_stores_nothing(client):
    r = client.post("/payouts/bulk", json={"items": [VALID, {"partner_id": "p-2"}]})

    assert r.status_code == 422
    assert submitted(client) == 0, "часть пачки записалась"


def test_bulk_with_invalid_amount_stores_nothing(client):
    r = client.post("/payouts/bulk", json={"items": [VALID, {**VALID, "amount": -500}]})

    assert r.status_code == 422
    assert submitted(client) == 0


@pytest.mark.parametrize("size", [0, None], ids=["empty", "over_limit"])
def test_bulk_size_is_limited(client, size):
    n = api.BULK_MAX_ITEMS + 1 if size is None else size

    r = client.post("/payouts/bulk", json={"items": [VALID] * n})

    assert r.status_code == 422


def test_bulk_accepts_valid_items(client):
    r = client.post("/payouts/bulk", json={"items": [VALID, {**VALID, "partner_id": "p-2"}]})

    assert r.status_code == 200
    assert r.json()["count"] == 2
    assert submitted(client) == 2


# --- A6, D-008: идемпотентность ---------------------------------------------------


def test_retry_with_same_idempotency_key_does_not_duplicate(client):
    first = client.post("/payouts", json=VALID, headers={"Idempotency-Key": "req-42"})
    retry = client.post("/payouts", json=VALID, headers={"Idempotency-Key": "req-42"})

    assert first.status_code == retry.status_code == 200
    assert retry.json()["payout_id"] == first.json()["payout_id"]
    assert submitted(client) == 1


def test_same_idempotency_key_with_other_data_is_409(client):
    client.post("/payouts", json=VALID, headers={"Idempotency-Key": "req-42"})

    r = client.post("/payouts", json={**VALID, "amount": 9999.0},
                    headers={"Idempotency-Key": "req-42"})

    assert r.status_code == 409
    assert submitted(client) == 1


def test_without_idempotency_key_each_request_is_new(client):
    client.post("/payouts", json=VALID)
    client.post("/payouts", json=VALID)

    assert submitted(client) == 2


def test_bulk_retry_with_item_keys_does_not_duplicate(client):
    items = [{**VALID, "idempotency_key": "b-1"},
             {**VALID, "partner_id": "p-2", "idempotency_key": "b-2"}]

    first = client.post("/payouts/bulk", json={"items": items})
    retry = client.post("/payouts/bulk", json={"items": items})

    assert retry.json()["payout_ids"] == first.json()["payout_ids"]
    assert submitted(client) == 2


def test_bulk_conflict_in_one_item_rolls_back_whole_batch(client):
    client.post("/payouts", json=VALID, headers={"Idempotency-Key": "taken"})
    items = [{**VALID, "partner_id": "p-new", "idempotency_key": "fresh"},
             {**VALID, "amount": 1.0, "idempotency_key": "taken"}]

    r = client.post("/payouts/bulk", json={"items": items})

    assert r.status_code == 409
    assert submitted(client) == 1, "первый элемент пачки записался"


# --- данные из задания проходят валидацию ----------------------------------------------


def test_sample_payouts_except_negative_pass_validation(client):
    """Файл читается обычным json.loads (раньше мешала лишняя запятая в
    CASE-08), и все заявки, кроме CASE-09 (−500), проходят валидацию."""
    path = pathlib.Path(__file__).parent.parent / "data" / "sample_payouts.json"
    cases = json.loads(path.read_text(encoding="utf8"))

    for case in cases:
        r = client.post("/payouts", json=case)
        expected = 422 if case["case"] == "CASE-09" else 200
        assert r.status_code == expected, (case["case"], r.text)


# --- D-036: примеры в /docs ------------------------------------------------------------


@pytest.mark.parametrize("path, schema", [("/payouts", "SubmitRequest"),
                                          ("/payouts/bulk", "BulkRequest")])
def test_docs_example_is_accepted(client, path, schema):
    """Без примера Swagger подставляет currency="string", и первый же
    Execute в /docs даёт 422."""
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    example = schemas[schema]["examples"][0]

    assert client.post(path, json=example).status_code == 200
