# LLM_app/web_search.py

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

    Функция НЕ содержит инструкций для модели: правила заданы один раз
    в chain_lc.SYSTEM_PROMPT (в т.ч. требование цитировать URL).
    """
    if not results:
        return ""

    lines = ["=== КОНТЕКСТ (ВЕБ-ИСТОЧНИКИ) ===", ""]
    for i, r in enumerate(results, 1):
        lines.append(f"\n[Источник {i}] {r.get('title', '')}")
        lines.append(f"URL: {r.get('url', '')}")
        lines.append((r.get("content") or "")[:1500])

    return "\n".join(lines)