# LLM_app/langgraph/context.py

"""
Блок #3 схемы: журнал ходов сессии и окно для промпта.

    Dialog Stash: In — Question, Answer;  Out — Context

Два слоя, которые легко перепутать:

    хранилище `_messages`  — полная стенограмма, append-only. Сюда попадает
                             каждый ход, включая неудачный: ответа нет,
                             ответ не подтверждён, ответ заменён веб-поиском.
                             Индексы здесь стабильны именно потому, что мы
                             ничего не выбрасываем по качеству.
    окно `render()`        — то, что реально уйдёт в промпт #4: несколько
                             последних ходов плюс текущий вопрос, и не длиннее
                             бюджета символов.

Отсюда ответ на «сохранять всё или экономить контекст»: сохраняем всё,
экономим на рендере. Плохой ответ остаётся в журнале (аудит, парность,
отладка), но его текст в промпт не попадает — см. `_format_answer`.

Порядок и индексы. Журнал — плоский список, где позиция задаёт роль:

    0 user:Q0        1 assistant:A0     ← ход 0 = (0, 1)
    2 user:Q1        3 assistant:A1     ← ход 1 = (2, 3)
    4 user:Q2                           ← ход 2 открыт: ответа ещё нет

`index % 2 == 0` — вопрос, `index % 2 == 1` — ответ, номер хода = `index // 2`.
Инвариант проверяется при записи (`enqueue`), поэтому двух вопросов подряд
в журнале быть не может — а значит `get_last_pair()` не гадает, где чей ответ.

Почему не очередь `deque(maxlen=3)`: maxlen молча выбрасывает старое и
сдвигает все индексы. Очередь нужна в #0, где важна только голова; здесь
нужен пронумерованный журнал — иначе `get_pair_by_index(1)` после третьего
хода вернёт не то, что возвращал до него.

Почему без `turn_id` в сообщениях: номер хода выводится из позиции, а
парность гарантирована записью. Отдельное поле пришлось бы синхронизировать
с порядком, то есть заводить второй источник правды.

Инструменты — пять групп:

    запись      enqueue(message)               дописать в конец, вернуть позицию
                put_question(question)         запись 1: открыть ход, вернуть номер
                commit(turn, answer)           запись 2: закрыть ход терминально
                put_by_index(i, message)       заменить объект целиком

    чтение      get_message_by_index(i)        реплика по позиции (-1 — с конца)
                get_pair_by_index(i)           (вопрос, ответ | None)
                get_last_pair()                последний ход
                get_last_qw() / get_last_an()  последние реплики по роли
                get_last_qw_with_no_ans()      открытый вопрос = текущий
                messages() / turns()
                __len__ / __iter__ / state / is_open / is_frozen

    изменение   update_last(**fields)          последнее сообщение, чем бы оно ни было
                update_last_answer(**fields)   только при закрытом ходе
                update_by_index(i, **fields)   правка реплики по позиции

    удаление    delete_last() / delete_last_pair() / delete_by_index(i) / clear()

    проекция    context(limit)                 замороженный снимок последних ходов
                render(limit, include_current) окно для промпта #4
                chunks_for_prompt()            чанки текущего вопроса

Все изменяющие методы возвращают то, что изменили: объект или список
удалённого. Ничего не происходит «молча».

Почему `context(limit)` возвращает `Context`, а не список: #4/#5/#9 умеют
читать только снимок — у него те же `question_text()`, `chunks_for_prompt()`
и `render()`, что у журнала. Снимок — глубокая копия последних `limit` ходов
и открытого вопроса. Он помечен `_frozen`: любая запись в него падает, потому
что по схеме Out блока #3 — «замороженный снимок», а не второй журнал. Так
падение #4/#5/#9 или повторный прогон не могут изменить сессию живого
пользователя.

Две проекции одного журнала, которые легко перепутать:

    queue   — весь журнал `_messages`: все реплики сессии, включая старые.
              Нужен для аудита и отладки, в промпт не попадает.
    context — `context(3)`: три хода, где последний — текущий вопрос, то есть
              по схеме 3 вопроса и до 2 ответов. Именно это видит #4, и именно
              это не может измениться задним числом.

Правила, которые держат эту свободу:

    1. Любое исключение отсюда — баг пайплайна, а не ситуация. Пустой вопрос
       отсекает #0, «поиск ничего не нашёл» — это text=None. Поэтому try/except
       имеет смысл ровно один: на весь ход, чтобы сессия выжила, а в finally
       ход закрывался (AssistantMessage с text=None), даже при отмене.

    2. Сообщение попадает в журнал в терминальном виде: флаги #5 и текст #9
       известны до записи. Живая правка нужна в двух случаях — поздняя
       информация и ретро-разметка. Текст ответа после записи не меняется
       никогда: веб-ответ — это другое сообщение, а не исправленное старое.

    3. Правка не последнего сообщения — тоже баг пайплайна. Отсюда
       `update_last_answer`: пока ход открыт, «последний ответ» принадлежит
       ПРЕДЫДУЩЕМУ ходу, и такой вызов должен падать, а не угадывать.

Чего класс не делает:
    * не знает про WebSocket и LLM — это транспорт (#0) и блоки #1–#9;
    * не решает, что считать галлюцинацией (#5) — он только читает флаги;
    * не удаляет сообщения по качеству: удаление всегда явное и только с конца;
    * не вставляет в середину: вставка сдвинула бы пары и номера всех ходов
      после неё, поэтому единственный способ добавить реплику — `enqueue`
      (или его смысловые обёртки `put_question` / `commit`).

Сессия — один объект на соединение, один писатель (worker в ws_lg.py),
поэтому блокировок здесь нет.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Iterator
from typing import Any, cast

from dotenv import load_dotenv

load_dotenv()


# Модель сообщений: #3 хранит их как есть и ничего не переупаковывает.
# Импорт подмодуля, а не пакета, чтобы не тянуть за собой #0 (intake).
from LLM_app.langgraph.message import (
    AssistantMessage,
    Chunk,
    Message,
    UserMessage,
    clip_text,
    unique_chunks,
)


# --- Настройки #3 -----------------------------------------------------------
# Сколько ходов попадает в снимок context(3): по схеме 3 вопроса (включая
# текущий) + до 2 ответов. Именно снимок видит #4, поэтому «3 хода» здесь
# считаются вместе с открытым вопросом, а не только закрытые пары.
CONTEXT_MAX_TURNS = int(os.getenv("CONTEXT_MAX_TURNS", "3"))
# Бюджет окна в символах. Одного лимита ходов мало: три полных ответа по
# ~800 токенов плюс чанки не влезают в LLM_NUM_CTX, и Ollama молча обрежет
# НАЧАЛО промпта — то есть SYSTEM_PROMPT с правилами.
CONTEXT_MAX_CHARS = int(os.getenv("CONTEXT_MAX_CHARS", "3000"))


class Context:
    """#3: журнал ходов сессии и замороженный снимок для промпта.

    Запись — через `enqueue` и его смысловые обёртки `put_question` (запись 1)
    и `commit` (запись 2). Чтение — `get_*` по индексу, `context(limit)` и
    `render()`. Снимок `context(3)` — единственное, что видят блоки #4/#5/#9:
    он глубоко скопирован и помечен `_frozen`, поэтому запись в него падает.

    Инвариант, который держит всё остальное: сообщения в журнале строго
    чередуются user → assistant → user → … Поэтому любое сообщение на чётной
    позиции — вопрос, на нечётной — ответ, и пары не нужно хранить отдельно.
    """

    def __init__(
        self,
        max_turns: int = CONTEXT_MAX_TURNS,
        max_chars: int = CONTEXT_MAX_CHARS,
    ) -> None:
        # Полная стенограмма (queue в схеме). Только append и удаление с конца.
        self._messages: list[Message] = []
        # Параметры окна: сколько ходов и сколько символов увидит #4.
        self._max_turns = max_turns
        self._max_chars = max_chars
        # Снимок #3 только для чтения. Журнал сессии — False.
        self._frozen = False

    # ------------------------------------------------------------------
    # 1. Запись
    # ------------------------------------------------------------------
    def enqueue(self, message: Message) -> int:
        """Дописать сообщение в очередь журнала. Возвращает его позицию.

        Проверка чередования — главная работа метода:

            * вопрос можно положить, только если предыдущая реплика — ответ
              (или журнал пуст): иначе получится ход без ответа;
            * ответ можно положить, только если открыт ход: иначе ответ
              окажется без вопроса.

        Ошибка здесь — не придирка: пропущенный в `except` ответ ломает
        парность, и дальше весь диалог разъезжается молча.

        Прямой вызов нужен для диагностики и восстановления; в пайплайне
        пишут через `put_question` (вопрос) и `commit` (терминальный ответ).
        """
        self._ensure_mutable()
        if not isinstance(message, (UserMessage, AssistantMessage)):
            raise TypeError(f"ожидалось сообщение диалога, получено {type(message).__name__}")

        count = len(self._messages)
        if message.role == "user":
            if count % 2:
                raise RuntimeError(
                    f"ход {count // 2} уже открыт: предыдущий вопрос ждёт ответа "
                    f"(commit(turn, AssistantMessage))"
                )
        else:
            if not count % 2:
                raise RuntimeError(
                    f"нет открытого хода: ответ можно положить только после вопроса "
                    f"(в журнале {count} сообщений)"
                )

        self._messages.append(message)
        return count

    def put_question(self, question: UserMessage) -> int:
        """Запись 1 блока #3: открыть ход вопросом. Возвращает номер хода.

        Вопрос приходит уже обогащённым (#1 → #2): `chunks`, `entities` и
        `relation_types` — поля `UserMessage`, поэтому отдельных аргументов
        нет. Так #4 получает из снимка и текст вопроса, и то, по чему искали.

        Номер хода нужен, чтобы `commit` закрыл именно этот ход, а не
        последний по счёту: при отмене/ретрае ходы не должны разъезжаться.
        """
        if not isinstance(question, UserMessage):
            raise TypeError(
                f"put_question ожидает UserMessage, получено {type(question).__name__}"
            )
        self._ensure_mutable()
        if self.is_open:
            raise RuntimeError(
                f"ход {len(self) - 1} уже открыт: сначала commit(turn, AssistantMessage)"
            )
        self.enqueue(question)
        return len(self) - 1

    def commit(self, turn: int, answer: AssistantMessage) -> AssistantMessage:
        """Запись 2 блока #3: закрыть ход терминальным ответом.

        «Терминальным» — значит, текст и флаги #5/#9 уже известны. Черновик
        #4 сюда не попадает: если #5 признает его галлюцинацией или #9
        упадёт, пользователь ответа не видел, и хранить его как ответ нельзя.

        `answer.text is None` — легальное «ответа нет» (#8); `hallucinated=True`
        — ответ не подтверждён (#6). Оба состояния закрывают ход, поэтому
        следующий вопрос не окажется вторым вопросом подряд.
        """
        if not isinstance(answer, AssistantMessage):
            raise TypeError(
                f"commit ожидает AssistantMessage, получено {type(answer).__name__}"
            )
        self._ensure_mutable()
        if not self.is_open:
            raise RuntimeError(
                f"нет открытого хода: commit(turn, AssistantMessage) вызывается "
                f"после put_question (в журнале {len(self._messages)} сообщений)"
            )
        current = len(self) - 1
        if turn != current:
            raise RuntimeError(
                f"открыт ход {current}, а закрывают ход {turn}: "
                f"закрывать можно только последний"
            )
        self.enqueue(answer)
        return answer

    def put_by_index(self, index: int, message: Message) -> Message:
        """Заменить сообщение на позиции `index`. Возвращает прежнее.

        Это замена, а не вставка: вставка в середину сдвинула бы все пары
        после неё. Роль обязана совпадать — иначе на месте вопроса окажется
        ответ и чётность сломается.

        Нужно для точечной правки задним числом (например, переразметить
        старый ответ после смены правил #5).
        """
        self._ensure_mutable()
        position = self._position(index)
        previous = self._messages[position]
        if previous.role != message.role:
            raise ValueError(
                f"позиция {position} занята сообщением роли {previous.role!r}, "
                f"а заменяется на {message.role!r}"
            )
        self._messages[position] = message
        return previous

    # ------------------------------------------------------------------
    # 2. Изменение
    # ------------------------------------------------------------------
    def update_last(self, **fields: Any) -> Message:
        """Изменить последнее сообщение журнала — чем бы оно ни было.

        Симметрично `enqueue` / `delete_last`. Роль здесь не проверяется:
        если последняя реплика — вопрос, а передан `hallucinated=True`,
        исключение придёт из `update()` самого сообщения («у вопроса нет
        полей: 'hallucinated'»), и это правильный ответ.
        """
        self._ensure_mutable()
        if not self._messages:
            raise IndexError("журнал пуст: изменять нечего")
        message = self._messages[-1]
        message.update(**fields)
        return message

    def update_last_answer(self, **fields: Any) -> AssistantMessage:
        """Изменить последний ответ. Требует закрытого хода.

        Проверка `is_open` — не формальность. Пока ход открыт, `get_last_an()`
        вернул бы ответ ПРЕДЫДУЩЕГО хода, и правка ушла бы не туда — молча.
        Здесь такой вызов падает: значит, ответ ещё не записан, и править
        нечего.
        """
        self._ensure_mutable()
        if not self._messages:
            raise IndexError("журнал пуст: изменять нечего")
        if self.is_open:
            raise RuntimeError(
                f"ход {len(self) - 1} открыт: ответа ещё нет, править нечего"
            )
        answer = self.get_last_an()
        if answer is None:
            raise IndexError("в журнале нет ни одного ответа")
        answer.update(**fields)
        return answer

    def update_by_index(self, index: int, **fields: Any) -> Message:
        """Изменить поля реплики по позиции.

        В отличие от `put_by_index` объект остаётся тем же — меняются только
        переданные поля. Поля проверяются до первой записи (см. `update()`
        в message.py), поэтому при ошибке реплика остаётся прежней.
        """
        self._ensure_mutable()
        message = self._messages[self._position(index)]
        message.update(**fields)
        return message

    # ------------------------------------------------------------------
    # 3. Удаление
    # ------------------------------------------------------------------
    def delete_last(self) -> Message:
        """Убрать последнее сообщение и вернуть его.

        Штатный сценарий — откат неудачной записи: положили ответ, увидели,
        что ошиблись адресатом. После этого ход снова открыт.
        """
        self._ensure_mutable()
        if not self._messages:
            raise IndexError("журнал пуст: удалять нечего")
        return self._messages.pop()

    def delete_last_pair(self) -> list[Message]:
        """Убрать последний ход целиком и вернуть его сообщения по порядку.

        Открытый ход (вопрос без ответа) — это одно сообщение, поэтому
        возвращается список из одного элемента.
        """
        self._ensure_mutable()
        if not self._messages:
            raise IndexError("журнал пуст: удалять нечего")
        if len(self._messages) % 2:
            return [self._messages.pop()]
        answer = self._messages.pop()
        question = self._messages.pop()
        return [question, answer]

    def delete_by_index(self, index: int) -> list[Message]:
        """Убрать ход, в который попадает позиция `index`. Возвращает его.

        Удалить одно сообщение из середины нельзя: на его месте останется
        «дыра» в чередовании. Поэтому метод удаляет ход целиком — пару
        (вопрос, ответ). Разрешено только с конца журнала: иначе индексы
        всех последующих ходов сдвинутся, и сохранённые снаружи номера
        станут врать.

        Правило простое: либо `index` — последнее сообщение (снимаем одно),
        либо `index` — вопрос последней пары (снимаем пару).
        """
        self._ensure_mutable()
        position = self._position(index)
        last = len(self._messages) - 1

        if position == last:
            return [self._messages.pop()]
        if position == last - 1 and position % 2 == 0:
            return self.delete_last_pair()
        raise RuntimeError(
            f"удаление из середины разорвёт пары: позиция {position} из {len(self._messages)}, "
            f"удалять можно только с конца (delete_last / delete_last_pair)"
        )

    def clear(self) -> None:
        """Забыть весь диалог. Сессия живёт в памяти, отдельного хранилища нет."""
        self._ensure_mutable()
        self._messages.clear()

    # ------------------------------------------------------------------
    # 4. Чтение по индексу и роли
    # ------------------------------------------------------------------
    def get_message_by_index(self, index: int) -> Message:
        """Сообщение по позиции. Отрицательный индекс — с конца, как в списках."""
        return self._messages[self._position(index)]

    def get_pair_by_index(self, pair_index: int) -> tuple[UserMessage, AssistantMessage | None]:
        """Ход по номеру: (вопрос, ответ). Ответ `None` — ход ещё открыт.

        `None` бывает ровно у последнего хода и только пока идёт обработка.
        """
        turns = len(self)
        if pair_index < 0:
            pair_index += turns
        if not 0 <= pair_index < turns:
            raise IndexError(f"нет хода {pair_index}: всего ходов {turns}")

        position = pair_index * 2
        question = cast(UserMessage, self._messages[position])
        answer = cast(
            AssistantMessage | None,
            self._messages[position + 1] if position + 1 < len(self._messages) else None,
        )
        return question, answer

    def get_last_pair(self) -> tuple[UserMessage, AssistantMessage | None] | None:
        """Последний ход или `None`, если журнал пуст."""
        if not self._messages:
            return None
        return self.get_pair_by_index(len(self) - 1)

    def get_last_qw(self) -> UserMessage | None:
        """Последний вопрос сессии — открытый, если ход ещё не закрыт."""
        for message in reversed(self._messages):
            if isinstance(message, UserMessage):
                return message
        return None

    def get_last_an(self) -> AssistantMessage | None:
        """Последний ответ сессии — в том числе ответ без текста (`text=None`)."""
        for message in reversed(self._messages):
            if isinstance(message, AssistantMessage):
                return message
        return None

    def get_last_qw_with_no_ans(self) -> UserMessage | None:
        """Вопрос, на который ещё нет ответа. `None` — все ходы закрыты.

        Это и есть «текущий вопрос»: именно его увидит #4 последней строкой
        окна, и именно на него отвечает пайплайн.
        """
        if len(self._messages) % 2 == 0:
            return None
        return cast(UserMessage, self._messages[-1])

    def question_text(self) -> str:
        """Текст текущего вопроса.

        Открытый ход берётся как есть, закрытый — последний вопрос сессии:
        так блоки можно вызывать и на только что закрытом ходе (отладка,
        повторная проверка). Пустой журнал — ошибка вызывающего кода.
        """
        question = self.get_last_qw_with_no_ans() or self.get_last_qw()
        if question is None:
            raise ValueError("в контексте нет вопроса: блок вызывается внутри хода")
        return question.text

    @property
    def is_open(self) -> bool:
        """True, если последний ход не закрыт ответом."""
        return len(self._messages) % 2 == 1

    # ------------------------------------------------------------------
    # 5. Весь журнал
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        """Число ходов, включая открытый. Ход = вопрос + ответ (`None`, пока нет)."""
        return (len(self._messages) + 1) // 2

    def messages(self) -> list[Message]:
        """Копия списка журнала в порядке поступления.

        Копируется список, а не сообщения: объекты остаются живыми, чтобы
        отладка видела актуальные поля. Для изоляции от сессии используйте
        `context(limit)` — он копирует и сообщения.
        """
        return list(self._messages)

    def __iter__(self) -> Iterator[Message]:
        """Пройти по журналу без копии: `for message in ctx`.

        Отдаёт живые объекты — для чтения это то, что нужно; для правки
        используйте `update_*`, чтобы изменение шло через проверки.
        """
        return iter(self._messages)

    def turns(self) -> list[tuple[UserMessage, AssistantMessage | None]]:
        """Все ходы по порядку: [(Q0, A0), (Q1, A1), (Q2, None)]."""
        return [self.get_pair_by_index(index) for index in range(len(self))]

    def context(self, limit: int | None = None) -> Context:
        """Out блока #3: замороженный снимок последних `limit` ходов.

        Это глубокая копия, а не окно в журнал. Мутация снимка не меняет
        сессию, а любая попытка записи в него падает (`_frozen`). Именно
        поэтому #4/#5/#9 получают снимок, а не живой `Context`: повторный
        прогон или упавший блок не должны оставлять следов у пользователя.

        `limit` считает ходы целиком, включая открытый: `context(3)` при
        открытом текущем вопросе вернёт его и два предыдущих хода.
        """
        limit = self._max_turns if limit is None else limit
        if limit < 1:
            raise ValueError(f"context(limit) требует limit ≥ 1, получено {limit}")

        # Отсчёт всегда начинается с вопроса: срез вида «[A0, Q1]» сломал бы
        # чётность ролей в снимке.
        start = max(0, len(self) - limit) * 2
        snapshot = Context(max_turns=limit, max_chars=self._max_chars)
        snapshot._messages = copy.deepcopy(self._messages[start:])
        snapshot._frozen = True
        return snapshot

    @property
    def is_frozen(self) -> bool:
        """True — это снимок `context(limit)`, запись в него запрещена."""
        return self._frozen

    @property
    def state(self) -> str:
        """Состояние журнала одной строкой — для логов и отладки."""
        kind = "снимок" if self._frozen else "журнал"
        status = "открыт" if self.is_open else "закрыт"
        return (
            f"{kind}: ходов {len(self)} ({status}), сообщений {len(self._messages)}, "
            f"окно: ходов ≤ {self._max_turns}, символов ≤ {self._max_chars}"
        )

    def __repr__(self) -> str:
        return f"Context({self.state})"

    # ------------------------------------------------------------------
    # 6. Промпт
    # ------------------------------------------------------------------
    def chunks_for_prompt(self) -> list[Chunk]:
        """Чанки последнего вопроса, без дублей, в порядке первого появления.

        Берём именно последний вопрос: поиск (#2) выполняется под конкретный
        вопрос, и чанки прошлых ходов уже отражены в текстах прошлых ответов.
        Потолок числа чанков живёт в #2 (`MAX_TOTAL_CHUNKS`) — здесь только
        дедупликация, чтобы #4 не увидел один фрагмент дважды.
        """
        question = self.get_last_qw()
        if question is None:
            return []
        return unique_chunks(question.chunks)

    def render(self, limit: int | None = None, include_current: bool = True) -> str:
        """Собрать окно диалога для промпта.

            user: Можно ли пить алкоголь с пароксетином?
            assistant: Одновременный приём не рекомендуется…
            user: А какие побочки?

        `limit` — сколько закрытых ходов брать (по умолчанию `CONTEXT_MAX_TURNS`).
        Текущий вопрос добавляется последней строкой и не режется никогда:
        без него #4 нечего отвечать, а окно без вопроса — это просто справка.

        Второй регулятор — бюджет символов: пока окно не влезает, выбрасываем
        самые старые ходы. Единственный оставшийся ход, который всё равно
        длиннее бюджета, обрезается по концу.
        """
        limit = self._max_turns if limit is None else limit

        completed = self._completed_pairs()
        completed = completed[-limit:] if limit > 0 else []

        current = self.get_last_qw_with_no_ans() if include_current else None
        tail = f"user: {current.text}" if current is not None else ""

        budget = self._max_chars - (len(tail) + 1 if tail else 0)
        blocks = [self._format_pair(question, answer) for question, answer in completed]

        # +1 на перевод строки между блоками. Выбрасываем самые старые ходы,
        # но последний оставшийся не выбрасываем: его обрезаем ниже — иначе
        # при большом бюджете окно осталось бы вовсе без истории.
        while len(blocks) > 1 and (budget <= 0 or self._size(blocks) > budget):
            blocks.pop(0)

        if blocks and (budget <= 0 or len(blocks[0]) + 1 > budget):
            blocks[0] = clip_text(blocks[0], budget - 1)
        blocks = [block for block in blocks if block]

        return "\n".join(blocks + ([tail] if tail else []))

    # ------------------------------------------------------------------
    # 7. Внутреннее
    # ------------------------------------------------------------------
    def _ensure_mutable(self) -> None:
        """Запретить запись в снимок #3.

        Снимок — это Out блока #3. Если #4/#5/#9 начнут в него писать, они
        незаметно изменят не только свой вход, но и (через общий объект)
        ожидания вызывающего кода. Поэтому любая запись сюда падает, а не
        копируется «на всякий случай».
        """
        if self._frozen:
            raise RuntimeError(
                "снимок #3 только для чтения: context(limit) — это Out блока #3, "
                "а не журнал сессии"
            )

    def _completed_pairs(self) -> list[tuple[UserMessage, AssistantMessage | None]]:
        """Только закрытые ходы — открытый в окно не входит отдельным блоком."""
        return [pair for pair in self.turns() if pair[1] is not None]

    @staticmethod
    def _size(blocks: list[str]) -> int:
        """Длина блоков вместе с переводами строк между ними."""
        return sum(len(block) + 1 for block in blocks)

    def _format_pair(
        self,
        question: UserMessage,
        answer: AssistantMessage | None,
    ) -> str:
        """Один ход в виде двух строк промпта."""
        return f"user: {question.text}\n{self._format_answer(answer)}"

    def _format_answer(self, answer: AssistantMessage | None) -> str:
        """Строка ответа с учётом его качества.

        Три состояния — три разных вида:

            ответ есть        → assistant: <текст>
            не подтверждён    → маркер без текста
            ответа нет        → маркер-заглушка

        У неподтверждённого ответа текст НЕ печатается, хотя в журнале он
        лежит. Причина не в экономии: ответ не показывался пользователю,
        значит, следующий вопрос не может на него ссылаться. Для модели это
        не часть диалога, а вот пример для подражания — вполне: 4B-модель
        охотно перескажет то, что увидела в контексте. Маркер оставляем,
        чтобы она не делала вид, что вопрос вообще не задавался.
        """
        if answer is None:
            return "assistant: [ответа нет — ход не закрыт]"
        if not answer.has_answer:
            return "assistant: [ответа нет — поиск не дал результатов]"
        if answer.hallucinated:
            return "assistant [не проверено, пользователю не показывалось]:"
        return f"assistant: {answer.text}"

    def _position(self, index: int) -> int:
        """Привести (возможно отрицательный) индекс к позиции списка."""
        position = index + len(self._messages) if index < 0 else index
        if not 0 <= position < len(self._messages):
            raise IndexError(
                f"нет сообщения {index}: в журнале {len(self._messages)} сообщений"
            )
        return position
