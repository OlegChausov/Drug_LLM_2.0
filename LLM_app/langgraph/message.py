# LLM_app/langgraph/message.py

"""
Сообщение диалога — минимальная единица контекста.

Модель:
    Chunk             — фрагмент источника, попавший в промпт
    UserMessage       — вопрос человека (обогащён чанками, сущностями, типами связей)
    AssistantMessage  — ответ ассистента (обогащён пометками качества)

Почему две роли — два класса, а не один с необязательными полями:
    набор полей у ролей разный по существу, а не случайно.
        * вопрос обогащается: `chunks` — результат поиска по вопросу;
        * ответ оценивается: `incomplete` / `hallucinated` / `source`.
    В одном классе половина полей всегда была бы мусором, а опечатка
    вроде `user_msg.hallucinated = True` проходила бы молча.

Почему без общего базового класса:
    у вопроса текст обязателен (`str`), у ответа — нет (`str | None`).
    Базовый класс пришлось бы объявить с `str | None`, и гарантия
    «у вопроса текст есть» исчезла бы у наследника. Дублируются три
    служебных поля — это дешевле, чем ослабленные типы.

Чего здесь нет:
    * `turn_id` — пары «вопрос/ответ» задаются порядком в Context (FIFO);
    * `source` у вопроса — для него происхождение всегда одно: вход (#0);
    * правил рендеринга (`user: ...`) — это делает Context;
    * проверки «неполный и выдуманный одновременно» — политика #5.

Текстовые кирпичи промптов (`clip_text`, `content_to_text`, `chunks_block`)
лежат здесь же, рядом с `Chunk`, а не в отдельном модуле: #4 и #5 обязаны
форматировать чанки ОДИНАКОВО, иначе градер проверяет не тот текст, который
видела модель. Один общий модуль — единственный способ удержать это
тождество без лишней прослойки.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

# Роль реплики. Литерал, а не свободная строка: опечатка "assistent"
# упадёт при первом же сравнении, а не в проде.
Role = Literal["user", "assistant"]


def _new_id() -> str:
    """Короткий идентификатор сообщения: 8 hex-символов, достаточно для логов."""
    return uuid.uuid4().hex[:8]


@dataclass(slots=True, kw_only=True)
class Chunk:
    """Один фрагмент источника, который видел генератор ответа.

    Храним и `id`, и `text`:
        * `text` — чтобы не ходить в Qdrant на каждой генерации и чтобы
          градер (#5) проверял ответ по тому же тексту, что видела модель;
        * `id` — ключ дедупликации: один и тот же чанк приходит и из
          векторного поиска, и из графа (там он лежит в `r.chunk_ids`).

    `document` и `section` — подпись источника для промпта («Препарат:
    Сертралин | Раздел: Нежелательные реакции»). Без них фрагмент в контексте
    выглядит безымянным куском текста.

    Ключ — id точки Qdrant, а НЕ "document#section": один раздел режется на
    несколько чанков (в живой коллекции 116 точек на 74 уникальных раздела,
    до 7 чанков на раздел), и такой ключ схлопнул бы разные тексты в один.
    """

    # id точки Qdrant в виде строки. Граф хранит те же id числами в r.chunk_ids,
    # поэтому это общее пространство id для обеих веток поиска.
    id: str
    # Текст фрагмента в том виде, в каком он попал в промпт.
    text: str
    # Релевантность от векторного поиска. У чанков из графа 0.0: косинусной
    # близости у них нет, и при дедупликации побеждает версия из Qdrant.
    score: float
    # Препарат (документ) и раздел инструкции — для подписи в промпте.
    document: str = ""
    section: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Плоский словарь — для логов, JSON и будущего кэша."""
        return {
            "id": self.id,
            "text": self.text,
            "score": self.score,
            "document": self.document,
            "section": self.section,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        """Обратное к `to_dict`. Новые поля читаются мягко — старые логи живы."""
        return cls(
            id=data["id"],
            text=data["text"],
            score=float(data["score"]),
            document=data.get("document", ""),
            section=data.get("section", ""),
        )


def unique_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Убрать повторы чанков по `id`, сохранив порядок первого появления.

    Из дублей остаётся тот, у кого выше `score`: это лучшее доказательство
    из найденных. Дубли реальны — Qdrant и граф могут вернуть один и тот же
    `document#section`, и каждый лишний чанк стоит ~200 токенов промпта.

    Ключ — `id`, а не текст: одинаковый текст в разных разделах — это два
    разных источника, их схлопывать нельзя.
    """
    best: dict[str, Chunk] = {}
    for chunk in chunks:
        previous = best.get(chunk.id)
        if previous is None or chunk.score > previous.score:
            best[chunk.id] = chunk  # порядок остаётся по первому появлению
    return list(best.values())


# --- Текстовые кирпичи промптов (#4/#9 и #5) --------------------------------

def clip_text(text: str, budget: int) -> str:
    """Обрезать по концу, уложившись в `budget` символов вместе с «…».

    Режем хвост: начало ответа обычно содержит главное, а конец —
    перечисление и дисклеймер.
    """
    if budget <= 0:
        return ""
    if len(text) <= budget:
        return text
    return text[: max(0, budget - 1)].rstrip() + "…"


def content_to_text(content: object) -> str:
    """Привести `response.content` к строке.

    LangChain отдаёт либо строку, либо список блоков (текст + служебные
    части). Нужен только текст: склеиваем строковые блоки, остальное
    молча пропускаем.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def chunks_block(chunks: list[Chunk], budget: int) -> tuple[str, int]:
    """Блок "=== КОНТЕКСТ ===" из чанков. Возвращает текст и число вошедших.

    Чанк входит целиком или не входит вовсе: половина абзаца в контексте
    хуже, чем отсутствие абзаца — модель достроит пропущенное.

    Если не влезает даже первый чанк, он обрезается: пустой блок при
    непустом поиске модель прочитает как «источников нет».
    """
    if not chunks:
        return "=== КОНТЕКСТ ===\n(источников нет)", 0

    lines = ["=== КОНТЕКСТ ==="]
    used = len(lines[0]) + 1
    included = 0
    first_piece = ""

    for number, chunk in enumerate(chunks, 1):
        title = " | ".join(part for part in (chunk.document, chunk.section) if part)
        head = f"[{number}] {title}".strip()
        piece = f"{head}\n{chunk.text.strip()}"
        if number == 1:
            first_piece = piece
        if used + len(piece) + 1 > budget:
            break
        lines.append(piece)
        used += len(piece) + 1
        included += 1

    if included == 0:
        lines.append(clip_text(first_piece, budget - used))
        included = 1

    return "\n".join(lines), included


@dataclass(slots=True, kw_only=True)
class UserMessage:
    """Вопрос человека.

    Обогащается результатами поиска (`chunks`), а также тем, что извлёк
    разбор вопроса: `entities` и `relation_types`. Пометок качества у вопроса
    нет: оценивать в нём нечего. Происхождение у вопроса всегда одно — вход
    (#0), поэтому поля `source` здесь нет.
    """

    # Текст вопроса. Пустым быть не может: пустые строки отсекает #0.
    text: str
    # Чанки, найденные по этому вопросу. Пустой список — норма (NER не нашёл
    # сущностей, поиск ничего не дал).
    chunks: list[Chunk] = field(default_factory=list)
    # Канонические английские имена сущностей вопроса (выход #1, до
    # сопоставления с графом): "sertraline", "alcohol".
    entities: list[str] = field(default_factory=list)
    # Какие типы связей нужны для ответа: CAUSES / TREATS / INTERACTS_WITH /
    # CONTAINS. Пустой список — тип не определён, граф обходится по всем.
    relation_types: list[str] = field(default_factory=list)
    # Идентификатор для логов и точечного обновления.
    id: str = field(default_factory=_new_id)
    # Время создания, unix time.
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        """Единственная проверка: у вопроса должен быть текст."""
        if not (self.text and self.text.strip()):
            raise ValueError("у вопроса не может быть пустого текста")

    @property
    def role(self) -> Role:
        """Роль реплики — нужна общему коду (логи, рендер)."""
        return "user"

    @property
    def has_answer(self) -> bool:
        """У вопроса текст есть всегда — свойство для единообразия обхода."""
        return True

    def update(self, **fields: Any) -> UserMessage:
        """Изменить поля вопроса. Возвращает себя для цепочки вызовов.

        Неизвестное поле — ошибка, а не тихое создание атрибута: иначе
        опечатка `chunk=[]` просто ничего бы не сделала.

        Проверка идёт ДО первой записи, поэтому вызов атомарен: при ошибке
        объект остаётся в прежнем состоянии. Иначе `update(text=..., bogus=1)`
        записал бы текст и только потом упал, а `try/except` у вызывающего
        вернул бы наполовину обновлённое сообщение.
        """
        unknown = [name for name in fields if name not in self.__slots__]
        if unknown:
            raise AttributeError(
                f"у вопроса нет полей: {', '.join(map(repr, unknown))}"
            )
        # Единственный инвариант класса проверяется и здесь: `__post_init__`
        # срабатывает только при создании, а `update(text=None)` иначе тихо
        # сделал бы вопрос без текста.
        if "text" in fields:
            text = fields["text"]
            if not (isinstance(text, str) and text.strip()):
                raise ValueError("у вопроса не может быть пустого текста")
        for name, value in fields.items():
            setattr(self, name, value)
        return self

    def to_dict(self) -> dict[str, Any]:
        """Плоский словарь с дискриминатором `role` для обратного разбора."""
        return {
            "role": self.role,
            "id": self.id,
            "text": self.text,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "entities": list(self.entities),
            "relation_types": list(self.relation_types),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserMessage:
        """Обратное к `to_dict`."""
        return cls(
            id=data["id"],
            text=data["text"],
            chunks=[Chunk.from_dict(item) for item in data.get("chunks", [])],
            entities=list(data.get("entities") or []),
            relation_types=list(data.get("relation_types") or []),
            created_at=float(data.get("created_at", 0.0)),
        )


@dataclass(slots=True, kw_only=True)
class AssistantMessage:
    """Ответ ассистента.

    `text=None` — легальное состояние «ответа нет»: поиск в сети не дал
    результатов или случилось исключение. Такое сообщение всё равно нужно,
    иначе в окне окажутся два вопроса подряд и парность «вопрос-ответ» сломается.

    Пометки `incomplete` / `hallucinated` здесь не проверяются на совместность:
    правило «так быть не может» — дело #5, а не свойства сообщения.
    """

    # Текст ответа. None — «ответа нет» (ветка #8).
    text: str | None
    # Какая функция создала текст: "generate" (#4, черновик),
    # "generate_web" (#9, веб-ответ), "web_search" (#7, ответа не нашлось).
    source: str
    # Ответ есть, но вопрос покрыт не полностью (вердикт #5).
    incomplete: bool = False
    # Ответ есть, но противоречит источникам (вердикт #5).
    hallucinated: bool = False
    # Идентификатор для логов и точечного обновления.
    id: str = field(default_factory=_new_id)
    # Время создания, unix time.
    created_at: float = field(default_factory=time.time)

    @property
    def role(self) -> Role:
        """Роль реплики — нужна общему коду (логи, рендер)."""
        return "assistant"

    @property
    def has_answer(self) -> bool:
        """True, если текст ответа есть (в отличие от «ответа нет»)."""
        return self.text is not None

    def update(self, **fields: Any) -> AssistantMessage:
        """Изменить поля ответа. Возвращает себя для цепочки вызовов.

        Основные сценарии:
            * градер пометил ответ: `update(hallucinated=True)`;
            * веб-ответ заменил черновик: `update(text=..., source="generate_web")`.

        Проверка идёт ДО первой записи, поэтому вызов атомарен: при ошибке
        объект остаётся в прежнем состоянии, а не наполовину обновлённым.
        """
        unknown = [name for name in fields if name not in self.__slots__]
        if unknown:
            raise AttributeError(
                f"у ответа нет полей: {', '.join(map(repr, unknown))}"
            )
        for name, value in fields.items():
            setattr(self, name, value)
        return self

    def to_dict(self) -> dict[str, Any]:
        """Плоский словарь с дискриминатором `role` для обратного разбора."""
        return {
            "role": self.role,
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "incomplete": self.incomplete,
            "hallucinated": self.hallucinated,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AssistantMessage:
        """Обратное к `to_dict`."""
        return cls(
            id=data["id"],
            text=data.get("text"),
            source=data["source"],
            incomplete=bool(data.get("incomplete", False)),
            hallucinated=bool(data.get("hallucinated", False)),
            created_at=float(data.get("created_at", 0.0)),
        )


# Любая реплика диалога. Именно этот союз будет лежать в Context.
Message = UserMessage | AssistantMessage


# --- Сериализация пары ------------------------------------------------------


def message_to_dict(message: Message) -> dict[str, Any]:
    """Привести любую реплику к плоскому словарю."""
    return message.to_dict()


def message_from_dict(data: dict[str, Any]) -> Message:
    """Восстановить реплику нужного класса по дискриминатору `role`."""
    role = data.get("role")
    if role == "user":
        return UserMessage.from_dict(data)
    if role == "assistant":
        return AssistantMessage.from_dict(data)
    raise ValueError(f"неизвестная роль в данных: {role!r}")
