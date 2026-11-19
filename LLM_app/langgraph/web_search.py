# LLM_app/langgraph/web_search.py

"""
Блок #7 схемы: поиск в вебе, когда RAG-ответа не хватило.

    #7  Web search   in: search_query   → list[{title, url, content}]

Почему отдельный модуль, а не часть #9: #7 и #9 падают независимо.
Пустой или упавший поиск — это терминальный `failed`, а не повод звать
модель с пустым блоком источников. Поэтому #7 отдаёт данные, а решение
идти в #9 принимает маршрут графа.

Чего модуль не делает:
    * не формирует промпт и не добавляет заголовков — правила и заголовок
      заданы в `generate.SYSTEM_PROMPT` и `generate_web`, иначе блок шёл бы
      под двумя заголовками подряд;
    * не решает, нужен ли веб: `search_query` готовит #5.
"""

import os
from tavily import TavilyClient

_client = None


def _get_client() -> TavilyClient:
    global _client
    if _client is None:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise RuntimeError("TAVILY_API_KEY не задан в .env")
        _client = TavilyClient(api_key=api_key)
    return _client


def search_web(question: str, max_results: int | None = None) -> list[dict]:
    """Синхронный поиск в Tavily. Возвращает list[{title, url, content}]."""
    if max_results is None:
        max_results = int(os.getenv("WEB_SEARCH_MAX_RESULTS", "3"))

    resp = _get_client().search(query=question, max_results=max_results)
    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": r.get("content", ""),
        }
        for r in resp.get("results", [])
    ]


def format_web_for_llm(results: list[dict]) -> str:
    """
    Превращает результаты Tavily в текстовый блок данных для промпта.

    Функция НЕ содержит инструкций для модели и НЕ ставит заголовок: правила
    заданы один раз в generate.SYSTEM_PROMPT (#4/#9), а заголовок
    "=== ВЕБ-ИСТОЧНИКИ ===" добавляет generate_web. Иначе блок шёл бы под
    двумя разными заголовками подряд.
    """
    if not results:
        return ""

    lines: list[str] = []
    for i, r in enumerate(results, 1):
        lines.append(f"\n[Источник {i}] {r.get('title', '')}")
        lines.append(f"URL: {r.get('url', '')}")
        lines.append((r.get("content") or "")[:1500])

    return "\n".join(lines).strip()
