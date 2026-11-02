# Data_making/deepseek_client.py
"""
Минимальный клиент DeepSeek API (OpenAI-совместимый) для ETL-скриптов.

Зачем отдельный модуль:
  - ключ читается из .env проекта (DEEP_SEEK_API_KEY, поддержан и DEEPSEEK_API_KEY);
  - единые ретраи на 429/5xx/timeout, иначе долгий прогон рвётся на первом сбое;
  - единый учёт токенов: по нему видно фактическую стоимость прогона;
  - JSON-режим и разбор ответа живут в одном месте.

Здесь НЕТ бизнес-логики извлечения сущностей/связей — только транспорт.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# В .env ключ лежит как DEEP_SEEK_API_KEY; старое имя поддержано для совместимости.
API_KEY = (os.getenv("DEEP_SEEK_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "").strip()
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
TIMEOUT = float(os.getenv("DEEPSEEK_TIMEOUT", "180"))
RETRIES = max(1, int(os.getenv("DEEPSEEK_RETRIES", "5")))


class DeepSeekError(RuntimeError):
    """Любая невосстановимая ошибка вызова DeepSeek."""


_session = requests.Session()
if API_KEY:
    _session.headers.update(
        {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        }
    )

# Накопительная статистика по процессу (для отчёта в конце прогона).
USAGE = {
    "calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
}


def _first_json_object(text: str) -> str:
    """
    Достаёт первый полный JSON-объект из ответа модели.

    json_object-режим обычно отдаёт чистый JSON, но модель может обернуть его
    в ```json ... ``` или добавить пояснение. Баланс скобок с учётом строк
    надёжнее, чем rfind('}') — тот склеивает два объекта подряд.
    """
    if not isinstance(text, str):
        return ""

    start = text.find("{")
    if start == -1:
        return ""

    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return ""


def chat_json(
    system: str,
    user: str,
    *,
    max_tokens: int = 1500,
    temperature: float = 0.0,
    model: str | None = None,
) -> dict:
    """
    Один вызов DeepSeek с JSON-ответом. Возвращает разобранный dict.

    Ретраи: 429/500/502/503/504 и сетевые ошибки. Пауза растёт экспоненциально
    (2, 4, 8, 16… c), сверху ограничена 60 c. Остальные HTTP-коды — сразу
    ошибка: повторять 400/401/403 бессмысленно.
    """
    if not API_KEY:
        raise DeepSeekError(
            "Не найден ключ DeepSeek. Добавьте DEEP_SEEK_API_KEY в .env "
            "(или DEEPSEEK_API_KEY)."
        )

    payload = {
        "model": model or MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "stream": False,
    }

    last_error = ""
    for attempt in range(RETRIES):
        try:
            resp = _session.post(
                f"{BASE_URL}/chat/completions",
                json=payload,
                timeout=TIMEOUT,
            )
        except requests.RequestException as exc:
            last_error = f"сеть: {exc}"
            wait = min(60, 2 ** (attempt + 1))
            print(f">>> DEEPSEEK: {last_error} — повтор через {wait}s")
            time.sleep(wait)
            continue

        if resp.status_code == 200:
            data = resp.json()
            usage = data.get("usage") or {}
            USAGE["calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                USAGE[key] += int(usage.get(key) or 0)

            choices = data.get("choices") or []
            if not choices:
                raise DeepSeekError(f"Пустой choices в ответе: {str(data)[:300]}")
            content = (choices[0].get("message") or {}).get("content") or ""

            raw = _first_json_object(content)
            if not raw:
                raise DeepSeekError(
                    f"В ответе модели нет JSON-объекта: {content[:300]!r}"
                )
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise DeepSeekError(
                    f"Битый JSON: {exc}; фрагмент: {raw[:300]!r}"
                ) from exc
            if not isinstance(parsed, dict):
                raise DeepSeekError(f"Ожидался JSON-объект, получено: {type(parsed)}")
            return parsed

        if resp.status_code in (429, 500, 502, 503, 504):
            last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            wait = min(60, 2 ** (attempt + 1))
            print(f">>> DEEPSEEK: {last_error} — повтор через {wait}s")
            time.sleep(wait)
            continue

        raise DeepSeekError(f"HTTP {resp.status_code}: {resp.text[:300]}")

    raise DeepSeekError(f"DeepSeek: исчерпаны ретраи ({RETRIES}). Последняя ошибка: {last_error}")


def usage_report() -> str:
    """Строка со статистикой токенов для итогового отчёта."""
    return (
        f"вызовов={USAGE['calls']} "
        f"prompt_tokens={USAGE['prompt_tokens']} "
        f"completion_tokens={USAGE['completion_tokens']} "
        f"total_tokens={USAGE['total_tokens']}"
    )
