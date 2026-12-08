"""
Регистр партнёрских выплат.

Хранит заявки в SQLite-файле, общем для процесса API и процесса воркера
(DECISIONS.md, D-003). Жизненный цикл заявки:

    queued ──take_next/claim──► processing ──approve──────────► approved
      ▲                            │        ──reject───────────► rejected
      │                            │        ──send_to_manual───► manual_review
      └──fail_attempt (с паузой)───┤
      └──release (без попытки)─────┤
                                   └─ аренда истекла → снова доступна;
                                      после MAX_TRIES → manual_review

Решения финальны (D-001). Записать решение может только текущий владелец
аренды (lease): воркер, чья аренда истекла, не перезапишет нового.
"""
import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

DEFAULT_DB_PATH = os.getenv(
    "PAYOUTS_DB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "payouts.db"),
)

MAX_TRIES = 3
LEASE_SECONDS = 120.0           # с запасом больше таймаута LLM (D-004, D-014)
BACKOFF_BASE_SECONDS = 2.0      # пауза перед повтором: 2, 4, 8 … с
BACKOFF_MAX_SECONDS = 60.0
BUSY_TIMEOUT_MS = 5000

QUEUED, PROCESSING = "queued", "processing"
APPROVED, REJECTED, MANUAL_REVIEW = "approved", "rejected", "manual_review"

SCHEMA = """
CREATE TABLE IF NOT EXISTS payouts (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    id              TEXT    UNIQUE,
    idempotency_key TEXT    UNIQUE,
    partner_id      TEXT    NOT NULL,
    amount          REAL    NOT NULL,
    currency        TEXT    NOT NULL,
    raw_text        TEXT    NOT NULL DEFAULT '',
    state           TEXT    NOT NULL DEFAULT 'queued',
    tries           INTEGER NOT NULL DEFAULT 0,
    verdict         TEXT,
    notes           TEXT    NOT NULL DEFAULT '[]',
    created_at      REAL    NOT NULL,
    decided_at      REAL,
    next_attempt_at REAL    NOT NULL DEFAULT 0,
    lease           TEXT,
    locked_until    REAL
);
CREATE INDEX IF NOT EXISTS idx_payouts_queue   ON payouts(state, next_attempt_at, seq);
CREATE INDEX IF NOT EXISTS idx_payouts_partner ON payouts(partner_id, state, created_at);
"""

COLUMNS = ("seq, id, partner_id, amount, currency, raw_text, state, tries, "
           "verdict, notes, created_at, decided_at, next_attempt_at, lease, "
           "locked_until")


class NewPayout(NamedTuple):
    """Данные новой заявки — уже проверенные на границе API."""
    partner_id: str
    amount: float
    currency: str
    raw_text: str = ""
    idempotency_key: Optional[str] = None


class ApprovalCap(NamedTuple):
    """Потолок одобренных сумм партнёра по заявкам, поданным в [start, end)."""
    currency: str
    start: float
    end: float
    limit: float


class PayoutNotFound(LookupError):
    """Заявки с таким id нет."""


class InvalidTransition(Exception):
    """Переход недопустим: заявка не в нужном состоянии или аренда чужая."""


class IdempotencyConflict(Exception):
    """Тот же Idempotency-Key пришёл с другими данными заявки."""


def _row_to_item(row: sqlite3.Row) -> dict:
    """Строка БД → новый dict. Изменение dict не меняет заявку."""
    return {
        "id": row["id"],
        "seq": row["seq"],
        "partner_id": row["partner_id"],
        "amount": row["amount"],
        "currency": row["currency"],
        "raw_text": row["raw_text"],
        "state": row["state"],
        "tries": row["tries"],
        "verdict": json.loads(row["verdict"]) if row["verdict"] else None,
        "notes": json.loads(row["notes"]),
        "ts": row["created_at"],
        "decided_at": row["decided_at"],
        "next_attempt_at": row["next_attempt_at"],
        "lease": row["lease"],
        "locked_until": row["locked_until"],
    }


def _backoff(tries: int) -> float:
    return min(BACKOFF_BASE_SECONDS * 2 ** (tries - 1), BACKOFF_MAX_SECONDS)


class PayoutRegistry:
    def __init__(self, db_path: str = DEFAULT_DB_PATH,
                 clock: Callable[[], float] = time.time):
        self._db_path = db_path
        self._clock = clock
        self._local = threading.local()
        self._connections: List[sqlite3.Connection] = []
        self._connections_lock = threading.Lock()

    # --- соединение и транзакции -------------------------------------------

    def _db(self) -> sqlite3.Connection:
        """Своё соединение на каждый поток (D-019): транзакции разных
        потоков пула FastAPI не перемешиваются. Открывается лениво — импорт
        модуля не создаёт файл БД (D-017)."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                self._db_path,
                isolation_level=None,      # autocommit; транзакции — явно
                check_same_thread=False,   # только чтобы close() мог закрыть из другого потока
            )
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            self._local.conn = conn
            with self._connections_lock:
                self._connections.append(conn)
        return conn

    def _write(self, fn):
        """Выполнить fn(db) в одной транзакции записи (BEGIN IMMEDIATE:
        блокировка на запись берётся сразу, без гонки за неё позже)."""
        db = self._db()
        db.execute("BEGIN IMMEDIATE")
        try:
            result = fn(db)
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")
        return result

    def close(self) -> None:
        with self._connections_lock:
            for conn in self._connections:
                conn.close()
            self._connections = []
        self._local = threading.local()

    # --- создание ----------------------------------------------------------

    def submit(self, partner_id: str, amount: float, currency: str,
               raw_text: str, idempotency_key: Optional[str] = None) -> str:
        """Создать заявку. С тем же idempotency_key и теми же данными —
        вернуть существующую (D-008)."""
        new = NewPayout(partner_id, amount, currency, raw_text, idempotency_key)
        return self._write(lambda db: self._insert(db, new))

    def submit_many(self, payouts: Sequence["NewPayout"]) -> List[str]:
        """Создать пачку одной транзакцией: всё или ничего (A3)."""
        return self._write(lambda db: [self._insert(db, p) for p in payouts])

    def _insert(self, db, new: "NewPayout") -> str:
        if new.idempotency_key is not None:
            existing = db.execute(
                "SELECT id, partner_id, amount, currency, raw_text "
                "FROM payouts WHERE idempotency_key = ?",
                (new.idempotency_key,)).fetchone()
            if existing is not None:
                stored = (existing["partner_id"], existing["amount"],
                          existing["currency"], existing["raw_text"])
                if stored != (new.partner_id, new.amount, new.currency, new.raw_text):
                    raise IdempotencyConflict(new.idempotency_key)
                return existing["id"]
        cur = db.execute(
            "INSERT INTO payouts (idempotency_key, partner_id, amount, "
            "currency, raw_text, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (new.idempotency_key, new.partner_id, new.amount, new.currency,
             new.raw_text, self._clock()))
        pid = "pay-%d" % cur.lastrowid
        db.execute("UPDATE payouts SET id = ? WHERE seq = ?", (pid, cur.lastrowid))
        return pid

    # --- взятие в обработку ------------------------------------------------

    def take_next(self) -> Optional[dict]:
        """Атомарно взять следующую заявку: самую старую из готовых
        `queued` или `processing` с истёкшей арендой (R5).

        Один UPDATE … RETURNING: между выбором и пометкой строки другой
        процесс вклиниться не может, поэтому одну заявку два воркера не
        получат (= не заплатят дважды).
        """
        def tx(db):
            now = self._clock()
            self._expire_exhausted_leases(db, now)
            row = db.execute(
                f"""UPDATE payouts
                    SET state = ?, tries = tries + 1,
                        lease = ?, locked_until = ?
                    WHERE seq = (
                        SELECT seq FROM payouts
                        WHERE (state = ? AND next_attempt_at <= ?)
                           OR (state = ? AND locked_until < ?)
                        ORDER BY seq LIMIT 1)
                    RETURNING {COLUMNS}""",
                (PROCESSING, uuid.uuid4().hex, now + LEASE_SECONDS,
                 QUEUED, now, PROCESSING, now)).fetchone()
            return _row_to_item(row) if row else None
        return self._write(tx)

    def claim(self, pid: str) -> dict:
        """Атомарно взять КОНКРЕТНУЮ заявку, только если она в `queued`
        (для POST /payouts/{id}/review, D-005)."""
        def tx(db):
            now = self._clock()
            row = db.execute(
                f"""UPDATE payouts
                    SET state = ?, tries = tries + 1,
                        lease = ?, locked_until = ?
                    WHERE id = ? AND state = ?
                    RETURNING {COLUMNS}""",
                (PROCESSING, uuid.uuid4().hex, now + LEASE_SECONDS,
                 pid, QUEUED)).fetchone()
            if row is None:
                self._raise_for(db, pid, "заявка не в очереди")
            return _row_to_item(row)
        return self._write(tx)

    def _expire_exhausted_leases(self, db, now: float) -> None:
        """Брошенная обработка на последней попытке — к человеку, а не в
        бесконечный цикл (D-001)."""
        db.execute(
            """UPDATE payouts
               SET state = ?, lease = NULL, locked_until = NULL,
                   decided_at = ?,
                   notes = json_insert(notes, '$[#]', ?)
               WHERE state = ? AND locked_until < ? AND tries >= ?""",
            (MANUAL_REVIEW, now,
             "обработка прерывалась %d раз(а)" % MAX_TRIES,
             PROCESSING, now, MAX_TRIES))

    # --- решения (только владелец аренды, только из processing) -------------

    def approve(self, pid: str, lease: str, verdict: dict,
                cap: Optional[ApprovalCap] = None) -> bool:
        """Одобрить. Если с этой заявкой партнёр превысит cap — ничего не
        записать и вернуть False. Сумма читается и одобрение пишется в одной
        транзакции записи, поэтому параллельные заявки видят друг друга
        (D-035)."""
        def tx(db):
            if cap is not None and self._exceeds(db, pid, cap):
                return False
            self._write_decision(db, pid, lease, APPROVED, verdict=verdict)
            return True
        return self._write(tx)

    def _exceeds(self, db, pid: str, cap: ApprovalCap) -> bool:
        row = db.execute("SELECT partner_id, amount FROM payouts WHERE id = ?",
                         (pid,)).fetchone()
        if row is None:
            raise PayoutNotFound(pid)
        # Читает через то же соединение потока, то есть внутри транзакции.
        approved = self.approved_amount_between(
            row["partner_id"], cap.currency, cap.start, cap.end)
        return approved + row["amount"] > cap.limit

    def reject(self, pid: str, lease: str, reason: str,
               verdict: Optional[dict] = None) -> None:
        self._decide(pid, lease, REJECTED, verdict=verdict, note=reason)

    def send_to_manual_review(self, pid: str, lease: str, reason: str,
                              verdict: Optional[dict] = None) -> None:
        self._decide(pid, lease, MANUAL_REVIEW, verdict=verdict, note=reason)

    def _decide(self, pid: str, lease: str, state: str,
                verdict: Optional[dict] = None,
                note: Optional[str] = None) -> None:
        self._write(lambda db: self._write_decision(
            db, pid, lease, state, verdict=verdict, note=note))

    def _write_decision(self, db, pid: str, lease: str, state: str,
                        verdict: Optional[dict] = None,
                        note: Optional[str] = None) -> None:
        cur = db.execute(
            """UPDATE payouts
               SET state = ?, verdict = ?, decided_at = ?,
                   lease = NULL, locked_until = NULL,
                   notes = CASE WHEN ? IS NULL THEN notes
                                ELSE json_insert(notes, '$[#]', ?) END
               WHERE id = ? AND state = ? AND lease = ?""",
            (state,
             json.dumps(verdict, ensure_ascii=False) if verdict else None,
             self._clock(), note, note, pid, PROCESSING, lease))
        if cur.rowcount == 0:
            self._raise_for(db, pid, "нет действующей аренды")

    # --- технический сбой и освобождение -----------------------------------

    def fail_attempt(self, pid: str, lease: str, error: str) -> None:
        """Технический сбой (таймаут, 5xx, невалидный ответ LLM): повтор с
        растущей паузой; после MAX_TRIES — на ручную проверку (D-001)."""
        def tx(db):
            row = db.execute(
                "SELECT tries FROM payouts WHERE id = ? AND state = ? AND lease = ?",
                (pid, PROCESSING, lease)).fetchone()
            if row is None:
                self._raise_for(db, pid, "нет действующей аренды")
            now = self._clock()
            note = "попытка %d: %s" % (row["tries"], error)
            if row["tries"] >= MAX_TRIES:
                db.execute(
                    """UPDATE payouts
                       SET state = ?, decided_at = ?, lease = NULL,
                           locked_until = NULL,
                           notes = json_insert(json_insert(notes, '$[#]', ?),
                                               '$[#]', ?)
                       WHERE id = ?""",
                    (MANUAL_REVIEW, now, note,
                     "LLM недоступна после %d попыток" % MAX_TRIES, pid))
            else:
                db.execute(
                    """UPDATE payouts
                       SET state = ?, next_attempt_at = ?, lease = NULL,
                           locked_until = NULL,
                           notes = json_insert(notes, '$[#]', ?)
                       WHERE id = ?""",
                    (QUEUED, now + _backoff(row["tries"]), note, pid))
        self._write(tx)

    def release(self, pid: str, lease: str) -> None:
        """Вернуть заявку в очередь, не тратя попытку (остановка воркера, W6)."""
        def tx(db):
            cur = db.execute(
                """UPDATE payouts
                   SET state = ?, tries = tries - 1, lease = NULL,
                       locked_until = NULL
                   WHERE id = ? AND state = ? AND lease = ?""",
                (QUEUED, pid, PROCESSING, lease))
            if cur.rowcount == 0:
                self._raise_for(db, pid, "нет действующей аренды")
        self._write(tx)

    def _raise_for(self, db, pid: str, why: str):
        row = db.execute("SELECT state FROM payouts WHERE id = ?",
                         (pid,)).fetchone()
        if row is None:
            raise PayoutNotFound(pid)
        raise InvalidTransition("%s: %s (состояние %s)" % (pid, why, row["state"]))

    # --- чтение ------------------------------------------------------------

    def find(self, pid: str) -> Optional[dict]:
        row = self._db().execute(
            f"SELECT {COLUMNS} FROM payouts WHERE id = ?", (pid,)).fetchone()
        return _row_to_item(row) if row else None

    def counters(self) -> dict:
        """Считается из статусов (D-002); возвращает новый dict."""
        rows = self._db().execute(
            "SELECT state, COUNT(*) AS n FROM payouts GROUP BY state").fetchall()
        by_state = {r["state"]: r["n"] for r in rows}
        return {
            "submitted": sum(by_state.values()),
            "approved": by_state.get(APPROVED, 0),
            "rejected": by_state.get(REJECTED, 0),
            "manual_review": by_state.get(MANUAL_REVIEW, 0),
        }

    def queued_total(self) -> int:
        return self._db().execute(
            "SELECT COUNT(*) FROM payouts WHERE state = ?", (QUEUED,)).fetchone()[0]

    def approved_by_currency(self, partner_id: str) -> Dict[str, float]:
        """Одобренные суммы партнёру по валютам — без смешивания (R7)."""
        rows = self._db().execute(
            "SELECT currency, SUM(amount) AS total FROM payouts "
            "WHERE partner_id = ? AND state = ? GROUP BY currency ORDER BY currency",
            (partner_id, APPROVED)).fetchall()
        return {r["currency"]: r["total"] for r in rows}

    def totals_by_partner(self, partner_id: str, currency: str = "USD") -> float:
        """Сумма одобренных выплат партнёру в одной валюте (R7)."""
        return self.approved_by_currency(partner_id).get(currency, 0.0)

    # --- история партнёра для проверок в коде (D-011) ------------------------

    def approved_amount_between(self, partner_id: str, currency: str,
                                start: float, end: float) -> float:
        """Одобрено партнёру в валюте по заявкам, поданным в [start, end)."""
        return self._db().execute(
            "SELECT COALESCE(SUM(amount), 0) FROM payouts "
            "WHERE partner_id = ? AND state = ? AND currency = ? "
            "AND created_at >= ? AND created_at < ?",
            (partner_id, APPROVED, currency, start, end)).fetchone()[0]

    def submissions_before(self, partner_id: str, since: float, up_to_seq: int) -> int:
        """Сколько заявок партнёр подал с момента `since` до заявки `up_to_seq`
        включительно (в любом статусе). Окно привязано к моменту подачи, а не
        к моменту обработки — результат не зависит от того, когда до заявки
        дошёл воркер (D-028)."""
        return self._db().execute(
            "SELECT COUNT(*) FROM payouts "
            "WHERE partner_id = ? AND created_at >= ? AND seq <= ?",
            (partner_id, since, up_to_seq)).fetchone()[0]
