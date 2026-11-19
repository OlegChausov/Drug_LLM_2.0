# LLM_app/langgraph/intake.py

"""
#0 Get Question with 0,5 sec gathering — весь вход сессии в одном объекте.

    WebSocket reader ──push()──► очередь ──next_question()──► "вопрос"

Почему очередь и склейка в одном классе:
    на схеме у #0 нет отдельного «inbox» — есть `Get Question with 0,5 sec
    gathering, Out: Question`. Очередь здесь не блок, а внутренность приёма:
    сообщения копятся в ней, пока человек печатает и пока занят предыдущий ход.

Что класс не делает:
    не знает про WebSocket (`ws`, `receive_text`), не хранит ходы, ответы и
    контекст. Это транспорт с одной стороны и #3 Dialog Stash с другой.
"""

from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

load_dotenv()


# --- Настройки #0 -----------------------------------------------------------
# Сколько ждать следующую реплику, прежде чем считать вопрос собранным.
GATHER_WINDOW_SEC = float(os.getenv("QUESTION_GATHER_SEC", "0.5"))
# Потолок на склейку: даже если человек пишет без пауз, ход не откладывается вечно.
MAX_GATHER_SEC = float(os.getenv("QUESTION_MAX_GATHER_SEC", "2.0"))
# Предел очереди: защита от роста памяти, если предыдущий ход завис,
# а человек продолжает печатать.
QUEUE_MAXSIZE = int(os.getenv("QUESTION_QUEUE_MAXSIZE", "10"))
# Печатать состояние очереди на каждом шаге. В проде это шум,
# при отладке склейки — единственный способ увидеть, что происходит.
DEBUG = os.getenv("QUESTION_DEBUG", "0").strip().lower() in {"1", "true", "yes", "on"}


class QuestionIntake:
    """#0: приём вопроса и склейка рядом пришедших реплик.

    Две роли:

    1. `push()` — вызывается читателем WebSocket. Только кладёт текст в буфер
       и никогда не блокируется. Пока предыдущий ход считается, сообщения
       копятся здесь и в хранилище не попадают.

    2. `next_question()` — вызывается воркером. Достаёт первую реплику и
       добирает всё, что придёт в ближайшие `window` секунд: «а какие побочки?»
       + «у сертралина» → один вопрос.

    Ожидание первого сообщения не ограничено: если человек молчит, воркер
    спит. Это pull-модель — работа начинается с приходом данных.
    """

    def __init__(
        self,
        window: float = GATHER_WINDOW_SEC,
        max_wait: float = MAX_GATHER_SEC,
        maxsize: int = QUEUE_MAXSIZE,
        debug: bool = DEBUG,
    ) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=maxsize)
        self._window = window
        self._max_wait = max_wait
        self._debug = debug

    # --- для WebSocket ------------------------------------------------------

    def push(self, text: str) -> bool:
        """Положить реплику в очередь. `False` — очередь переполнена.

        Пустая строка после `strip()` — не ход: возвращаем `True`
        (это не ошибка), но в очередь ничего не кладём.
        Метод синхронный: внутри `put_nowait`, ждать нечего.
        """
        text = text.strip()
        if not text:
            self._log("push: пустая строка, пропуск")
            return True
        if self._queue.full():
            self._log("push: очередь полна, отказ", text=text)
            return False
        self._queue.put_nowait(text)
        self._log("push: положил", text=text)
        return True

    # --- #0 -----------------------------------------------------------------

    async def next_question(self) -> str:
        """Дождаться первого сообщения и склеить с соседними.

        Возвращает готовый вопрос — уже без очереди и без служебных сообщений.
        Время ожидания отсчитывается от последней полученной реплики, но
        суммарно не дольше `max_wait`.

        Склейка идёт через перевод строки, а не пробел: в промпте видно, что
        это две реплики одного вопроса, а не одна кривая фраза.

        Из очереди забирается только один вопрос — сколько сообщений уже
        лежало и сколько склеилось, решает окно, а не размер очереди.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._max_wait

        self._log("next_question: старт", window=self._window, max_wait=self._max_wait)
        parts: list[str] = [await self._queue.get()]
        self._log("next_question: взял первую реплику", part=parts[0])

        while True:
            remaining = min(self._window, deadline - loop.time())
            if remaining <= 0:
                self._log("next_question: потолок max_wait исчерпан")
                break
            self._log("next_question: жду продолжение", timeout=round(remaining, 3))
            try:
                part = await asyncio.wait_for(self._queue.get(), timeout=remaining)
            except TimeoutError:
                self._log("next_question: окно закрылось, вопрос собран")
                break
            parts.append(part)
            self._log("next_question: добрал реплику", part=part)

        question = "\n".join(parts)
        self._log("next_question: вернул вопрос", parts=len(parts), question=question)
        return question

    # --- диагностика --------------------------------------------------------

    @property
    def state(self) -> str:
        """Состояние очереди одной строкой: сколько лежит и есть ли место."""
        return (
            f"в очереди {self._queue.qsize()}/{self._queue.maxsize} "
            f"(empty={self._queue.empty()}, full={self._queue.full()})"
        )

    def pending(self) -> list[str]:
        """Что ждёт обработки, без извлечения. Только для логов и отладки."""
        return list(self._queue._queue)  # noqa: SLF001 — чтение без извлечения

    def __len__(self) -> int:
        """Сколько реплик в очереди."""
        return self._queue.qsize()

    def _log(self, event: str, **fields: object) -> None:
        """Одна строка в stdout, если включён режим отладки.

        `flush=True` обязателен: без него при перенаправлении вывода строки
        копятся в буфере и при зависании не видно, на каком шаге встали.
        """
        if not self._debug:
            return
        extra = " ".join(f"{key}={value!r}" for key, value in fields.items())
        print(f"[#0] {event} | {self.state}" + (f" | {extra}" if extra else ""), flush=True)
