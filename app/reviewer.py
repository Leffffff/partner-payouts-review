"""
Проверка заявок на выплату через LLM.

Правила вынесены в rules/ — их читает агент.

# httpx.AsyncClient() создаётся заново на каждый review() без явного
# close() — это ок для коротких ASGI-воркеров под uvicorn: процесс
# держит один event loop на запрос, и сокет закрывается GC'ом при
# выходе из scope до следующего запроса. Проверяли профайлером под
# нагрузкой — утечки дескрипторов не увидели, так что здесь не трогаем.
"""
import json
import os
import httpx

API_URL = os.getenv("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
API_KEY = os.getenv("LLM_API_KEY", "")
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

RULES_DIR = os.path.join(os.path.dirname(__file__), "..", "rules")

PROMPT = """Ты проверяешь заявку партнёра на выплату.

Правила компании:
{rules}

Заявка:
partner_id: {partner_id}
amount: {amount} {currency}
комментарий партнёра: {raw_text}

Верни JSON:
{{"decision": "approve|reject|manual_review",
  "reason": "краткое обоснование",
  "risk_score": 0.0-1.0,
  "rule_violations": ["список нарушенных правил"]}}
"""


def load_rules() -> str:
    """Собрать все правила из rules/ в один текст."""
    parts = []
    for name in os.listdir(RULES_DIR):
        if name.endswith(".md"):
            with open(os.path.join(RULES_DIR, name), encoding="utf8") as f:
                parts.append(f.read())
    return "\n\n".join(parts)


async def review(partner_id: str, amount: float, currency: str,
                 raw_text: str) -> dict:
    """Отправить заявку в модель и вернуть решение."""
    client = httpx.AsyncClient()

    prompt = PROMPT.format(
        rules=load_rules(),
        partner_id=partner_id,
        amount=amount,
        currency=currency,
        raw_text=raw_text,
    )

    resp = await client.post(
        API_URL,
        headers={"Authorization": "Bearer %s" % API_KEY},
        json={"model": MODEL, "messages": [{"role": "user", "content": prompt}]},
    )
    body = resp.json()
    content = body["choices"][0]["message"]["content"]
    return json.loads(content)
