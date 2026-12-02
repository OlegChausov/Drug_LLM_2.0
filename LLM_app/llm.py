# LLM_app/llm.py

"""
Единая точка создания ChatOllama для всех ролей: main / extract / grader.

Почему именно так (критично для CPU-only и малой RAM):

1. Ollama держит в памяти ОДНУ загруженную копию на ИМЯ модели. Три роли с
   одинаковым именем (MODEL=qwen3:1.7b-t4) — это один процесс `ollama runner`,
   а не три. Разные имена — это разные копии: MODEL=qwen2.5:7b плюс
   MODEL_GRADER по умолчанию qwen3:1.7b-t4 = 2 модели в RAM (~7 ГБ RSS) и лишние
   10-30 с на загрузку с диска при каждом переключении.
   Поэтому MODEL_EXTRACT и MODEL_GRADER по умолчанию НАСЛЕДУЮТ MODEL.

2. num_ctx ОДИН на все роли. Ollama переиспользует раннер с учётом num_ctx:
   если главная генерация просит 8192, а разбор вопроса — 4096, модель выгружается и
   загружается заново на каждом переключении (на CPU — десятки секунд).
   Роли различаются только num_predict (длина ответа) — это runtime-опция,
   она раннер не перезагружает.

3. KV-cache — главный пожиратель RAM. Для qwen3:1.7b-t4 это ~150 КБ на токен
   контекста (f16): 4096 ≈ 0.6 ГБ, 8192 ≈ 1.2 ГБ, 32768 ≈ 4.8 ГБ.
   На машине без GPU 4096 — разумный потолок.

4. Думающие модели (qwen3, qwq, deepseek-r1) тратят токены на рассуждения.
   Для qwen3 `think=false` НЕ убирает рассуждения: Ollama оставляет их в
   `content`, и пользователь видит монолог «Хм, пользователь спрашивает…».
   `think=true` наоборот отделяет рассуждения в отдельное поле, а `content`
   содержит только готовый ответ. Поэтому основной модели рассуждения
   ВКЛЮЧЕНЫ (`LLM_THINK=1` по умолчанию), а #1/#5 (короткий JSON) — всегда
   с `reasoning=False`: там рассуждения только съедают лимит токенов.
"""

from __future__ import annotations

import asyncio
import os
import re
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, default)).strip())
    except (TypeError, ValueError):
        return default


# --- Модели: по умолчанию одна на все роли (см. п.1 в docstring) ---
MODEL = os.getenv("MODEL", "qwen3:1.7b-t4")
MODEL_EXTRACT = os.getenv("MODEL_EXTRACT") or MODEL
MODEL_GRADER = os.getenv("MODEL_GRADER") or MODEL

# --- Общий контекст для всех ролей (см. п.2 в docstring) ---
NUM_CTX = _env_int("LLM_NUM_CTX", 4096)

MAIN_NUM_PREDICT = _env_int("LLM_NUM_PREDICT", 1500)    # основной ответ
EXTRACT_NUM_PREDICT = _env_int("EXTRACT_NUM_PREDICT", 300)  # JSON-ответ разбора вопроса
GRADER_NUM_PREDICT = _env_int("GRADER_NUM_PREDICT", 200)  # JSON-вердикт градера

# Сколько держать модель в памяти между запросами ("0" — выгружать сразу).
KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")

# Рассуждения думающих моделей.
# 1 — модель думает «про себя»: Ollama отдаёт рассуждения отдельным полем,
#     а content содержит только готовый ответ.
# 0 — попытка выключить рассуждения. Для qwen3 это НЕ работает: монолог
#     остаётся в content и уходит пользователю. Оставлено для моделей,
#     которые действительно умеют выключать thinking.
THINK = str(os.getenv("LLM_THINK", "1")).strip().lower() in ("1", "true", "yes", "on")

# Модели, у которых Ollama поддерживает флаг `think`.
_THINKING_HINTS = ("qwen3", "qwq", "deepseek-r1", "magistral")

# В разных версиях langchain-ollama набор параметров ChatOllama отличается,
# поэтому неподдержанные ключи отбрасываем, а не падаем с TypeError.
#
# Интроспекция ChatOllama.model_fields — НЕ контракт конструктора: поля
# pydantic-модели описывают модель, а не аргументы __init__ (поле может
# переехать в alias или быть переименовано в новой версии пакета). Поэтому
# фильтрация по model_fields может и выбросить рабочий параметр, и пропустить
# нерабочий — а тогда ChatOllama(**kwargs) падает уже ПОСЛЕ фильтра.
# Единственный достоверный источник правды — сам конструктор: пробуем полный
# набор kwargs, а на ошибке убираем конкретный ключ (по имени из ошибки) и
# повторяем. Ошибку ловим как (TypeError, ValueError): pydantic v2 на лишние
# поля отвечает ValidationError, а он — наследник ValueError, не TypeError.
_UNEXPECTED_KEY_RE = re.compile(r"unexpected keyword argument '([^']+)'")


def _rejected_kwargs(exc: BaseException) -> set[str]:
    """Имена kwargs, которые конструктор не принял (по структуре/тексту ошибки)."""
    names: set[str] = set()

    errors = getattr(exc, "errors", None)          # pydantic.ValidationError
    if callable(errors):
        try:
            for err in errors():
                if "extra_forbidden" in str(err.get("type", "")):
                    loc = err.get("loc") or ()
                    if loc:
                        names.add(str(loc[0]))
        except Exception:                          # noqa: BLE001 — только диагностика
            pass

    match = _UNEXPECTED_KEY_RE.search(str(exc))    # TypeError от __init__
    if match:
        names.add(match.group(1))
    return names


def _build_chat_ollama(kwargs: dict, role: str) -> ChatOllama:
    """
    ChatOllama(**kwargs) с отбрасыванием ТОЛЬКО отвергнутых ключей.

    Прежний каскад «полный → без вкусовых → минимум» при одном плохом ключе
    терял num_ctx/num_predict/keep_alive целиком, то есть молча ронял
    настройки памяти и длины ответа. Здесь каждый ключ отбрасывается
    индивидуально и только после того, как конструктор его отверг.
    """
    remaining = dict(kwargs)
    for _ in range(len(remaining) + 1):
        try:
            return ChatOllama(**remaining)
        except (TypeError, ValueError) as exc:
            rejected = _rejected_kwargs(exc) & set(remaining)
            if not rejected:
                # Не смогли опознать ключ (ошибка не про лишний аргумент) —
                # дальнейшее выкидывание параметров бессмысленно.
                print(f">>> LLM({role}): ChatOllama отверг {sorted(remaining)}: {exc}")
                break
            for key in sorted(rejected):
                remaining.pop(key, None)
            print(
                f">>> LLM({role}): параметры не поддержаны langchain-ollama: "
                f"{sorted(rejected)} — пропущены"
            )

    # Последний шанс: то, без чего объект бессмыслен. Если и это не вышло —
    # падаем громко: тихо вернуть «почти рабочий» LLM хуже, чем не стартовать.
    model = kwargs.get("model")
    for fallback in ({"model": model, "base_url": OLLAMA_BASE_URL}, {"model": model}):
        try:
            return ChatOllama(**fallback)
        except (TypeError, ValueError) as exc:
            print(f">>> LLM({role}): ChatOllama({sorted(fallback)}) не создан: {exc}")
    raise RuntimeError(f"LLM({role}): не удалось создать ChatOllama")


def _is_thinking_model(name: str) -> bool:
    n = (name or "").lower()
    return any(h in n for h in _THINKING_HINTS)


def _make_llm(
    model: str,
    *,
    num_predict: int,
    json_mode: bool = False,
    temperature: float | None = None,
    reasoning: bool | None = None,
    role: str = "llm",
) -> ChatOllama:
    kwargs: dict = {
        "model": model,
        "base_url": OLLAMA_BASE_URL,
        "num_ctx": NUM_CTX,
        "num_predict": num_predict,
        "keep_alive": KEEP_ALIVE,
    }
    if json_mode:
        kwargs["format"] = "json"
    if temperature is not None:
        kwargs["temperature"] = temperature
    # Флаг передаём только думающим моделям: qwen2.5/phi3 его не поддерживают.
    if reasoning is not None and _is_thinking_model(model):
        kwargs["reasoning"] = reasoning       # Ollama: think=true/false

    mode = "—" if reasoning is None else ("on" if reasoning else "off")
    print(
        f">>> LLM({role}): model={model} num_ctx={NUM_CTX} "
        f"num_predict={num_predict} think={mode}"
    )

    return _build_chat_ollama(kwargs, role)


# --- Экземпляры на роль (объекты langchain, модель в Ollama — одна) ---
# Основной модели рассуждения нужны: иначе qwen3 вываливает их в content.
# #1/#5 — наоборот: у них JSON по шаблону, рассуждения только мешают.
main_llm = _make_llm(
    MODEL, num_predict=MAIN_NUM_PREDICT, reasoning=THINK, role="main",
)
extract_llm = _make_llm(
    MODEL_EXTRACT, num_predict=EXTRACT_NUM_PREDICT, json_mode=True, temperature=0,
    reasoning=False, role="extract",
)
grader_llm = _make_llm(
    MODEL_GRADER, num_predict=GRADER_NUM_PREDICT, json_mode=True,
    temperature=0, reasoning=False, role="grader",
)

MODELS_IN_USE = sorted({MODEL, MODEL_EXTRACT, MODEL_GRADER})
if len(MODELS_IN_USE) > 1:
    print(
        f">>> LLM: ВНИМАНИЕ, в пайплайне больше одной модели: {MODELS_IN_USE}. "
        f"Ollama будет держать их в памяти одновременно — на CPU и малой RAM "
        f"это дорого. Задайте MODEL_EXTRACT/MODEL_GRADER пустыми, чтобы они "
        f"наследовали MODEL."
    )


# ---------------------------------------------------------------------------
# Сериализация вызовов LLM — ДВА уровня
#
# Уровень 1 (llm_slot): «один LLM-ВЫЗОВ за раз».
# На CPU параллельные вызовы не ускоряются: Ollama всё равно выполняет их
# по очереди (OLLAMA_NUM_PARALLEL=1), но при этом держит несколько KV-cache
# слотов. Семафор делает очередь честной и предсказуемой по памяти.
#
# Уровень 2 (request_slot): «один ЗАПРОС за раз».
# Запрос к пайплайну — это 3-5 LLM-вызовов (разбор вопроса → генерация → градер →
# [веб] → генерация → градер), и между вызовами llm_slot отпускается.
# Без второго уровня шаги двух одновременных пользователей перемешиваются:
# суммарная работа та же, но любой шаг может встать за длинной генерацией
# «чужого» запроса, и латентность каждого непредсказуема. request_slot
# пропускает шаги одного запроса подряд (FIFO: кто раньше встал — тот раньше
# прошёл целиком), не давая вклиниться чужому разбору/градеру.
#
# LLM_REQUESTS_CONCURRENT=0 отключает уровень 2 (остаётся только честная
# очередь отдельных вызовов) — имеет смысл, если модель на GPU и вы хотите
# максимальную утилизацию ценой рваной латентности.
# ---------------------------------------------------------------------------
LLM_MAX_CONCURRENT = max(1, _env_int("LLM_MAX_CONCURRENT", 1))

# 1 — запросы выполняются по одному целиком; 0 — только постановочная
# сериализация отдельных вызовов (llm_slot), шаги запросов перемешиваются.
LLM_REQUESTS_CONCURRENT = _env_int("LLM_REQUESTS_CONCURRENT", 1)

_slot: asyncio.Semaphore | None = None
_request_slot: asyncio.Semaphore | None = None
_requests_waiting = 0                       # диагностика: сколько ждут очереди


def _sem() -> asyncio.Semaphore:
    global _slot
    if _slot is None:                     # лениво: не привязываемся к loop
        _slot = asyncio.Semaphore(LLM_MAX_CONCURRENT)
    return _slot


def _req_sem() -> asyncio.Semaphore | None:
    """Семафор запросов или None, если уровень 2 выключен (<=0)."""
    global _request_slot
    if LLM_REQUESTS_CONCURRENT <= 0:
        return None
    if _request_slot is None:             # лениво: не привязываемся к loop
        _request_slot = asyncio.Semaphore(LLM_REQUESTS_CONCURRENT)
    return _request_slot


@asynccontextmanager
async def llm_slot(role: str = "llm"):
    """
    Один LLM-запрос за раз при LLM_MAX_CONCURRENT=1.

    Uvicorn обслуживает запросы конкурентно, поэтому без семафора разбор вопроса второго
    пользователя стартовал бы во время генерации ответа первому: на CPU это
    два раннера в памяти (если включён параллелизм Ollama) либо рваная
    латентность из-за борьбы за ядра.

    Границы: слот берётся на ОДИН вызов и отпускается между шагами пайплайна.
    Упорядочивание шагов внутри запроса — задача request_slot.
    """
    async with _sem():
        yield


@asynccontextmanager
async def request_slot(label: str = "req"):
    """
    Атомарность запроса: пока один запрос идёт по пайплайну, шаги другого ждут.

    Оборачивает ВЕСЬ пайплайн (разбор вопроса → генерация → градер → [веб] → генерация →
    градер), но не берёт при этом llm_slot: внутри по-прежнему «один вызов за
    раз». Итог при LLM_REQUESTS_CONCURRENT=1: гарантируются обе границы —
    «один запрос за раз» и «один LLM-вызов за раз»; второй клиент получает
    полностью последовательное обслуживание, а не рваную латентность.

    Долгие НЕ-LLM шаги (веб-поиск) под этим слотом тоже находятся — это
    осознанно: иначе чужой разбор вопроса вклинивался бы между веб-поиском и второй
    генерацией, и атомарность запроса терялась бы.

    Вызывать не вокруг отправки текста клиенту, а только вокруг вычислений:
    медленный WebSocket не должен держать очередь остальных запросов.
    """
    global _requests_waiting
    sem = _req_sem()
    if sem is None:                       # уровень 2 выключен в конфиге
        yield
        return

    queued = sem.locked()
    if queued:
        _requests_waiting += 1
        print(
            f">>> LLM: запрос {label} в очереди "
            f"(параллельно {LLM_REQUESTS_CONCURRENT}, ждут {_requests_waiting})"
        )
    try:
        await sem.acquire()
    finally:
        # Счётчик ждущих снимаем и при отмене: слот в этом случае не получен,
        # освобождать нечего, но диагностика не должна «залипать».
        if queued and _requests_waiting:
            _requests_waiting -= 1

    try:
        yield
    finally:
        sem.release()
