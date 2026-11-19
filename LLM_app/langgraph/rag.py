# LLM_app/langgraph/rag.py

"""
Блоки #1 и #2 схемы: разбор вопроса и обогащение его контекстом.

    #1  Extract NERS and RELATIONS from last question   → extract_query()
    #2  Rag.py: Enrich question with rag context         → retrieve()

Граница между блоками явная:

    #1 extract_query(question) → {"entities": [...], "relation_types": [...]}
         │
         ├─ entities == []  → #2 НЕ выполняется: вопрос идёт в stash (#3),
         │                    а затем сразу в #4 generate (например, «привет»)
         │
         └─ entities != []  → #2 retrieve(question, entities, relation_types)
                              → chunks → stash (#3) → #4 generate

`enrich()` ниже — адаптер для кода, который работает с `UserMessage`:
он вызывает #1 (если результат не передан) и #2, но при пустых entities
пропускает #2 ровно так же, как это делает граф.

#1 — разбор вопроса:

    query = await extract_query(question)
        {"entities": ["sertraline"], "relation_types": ["CAUSES"]}

    Модель отдаёт канонические английские имена узлов графа и типы связей,
    нужные для ответа. Ответ разбирается устойчиво: лишний текст вокруг JSON,
    два объекта подряд, строка вместо списка — пайплайн это переживает.

#2 — обогащение (только когда #1 нашёл сущности):

    chunks = await retrieve(question, entities, relation_types)
        вход:  question, entities, relation_types (результат #1)
        выход: чанки без дублей, не больше MAX_TOTAL_CHUNKS

    Если entities пуст, retrieve() возвращает [] и ничего не ищет: по схеме
    вопрос идёт в stash (#3) и сразу в #4. Это же поведение повторяет
    адаптер enrich().

Порядок внутри #2:

    1. сущности нормализуются и мягко сопоставляются с узлами Neo4j;
    2. векторный поиск по Qdrant и обход графа идут ПАРАЛЛЕЛЬНО;
    3. чанки обеих веток дедуплицируются по id точки Qdrant;
    4. остаётся не больше MAX_TOTAL_CHUNKS — это и увидит #4.

Граф работает как индекс: он не отдаёт текст сам, а говорит, какие чанки
подтверждают найденные связи (`r.chunk_ids`), а тексты берутся из Qdrant по
этим id. Поэтому у чанков обеих веток одно пространство id.

Схема графа (Data_making/load_graph.py):
  - каждая сущность — узел :Entity с уникальным english_name и меткой типа
    (:Drug, :DrugClass, :Condition, :Symptom, :SideEffect, :Substance,
     :Enzyme, :Measurement, :Procedure);
  - рёбра — настоящие типы: CONTAINS, TREATS, CAUSES, INTERACTS_WITH
    (в старом графе было :RELATION с типом в r.type — этот код с ним
     несовместим, и это осознанно);
  - свойства ребра: chunk_ids, documents, quotes, confidence, fallback.

Нижнеуровневые функции (оставлены публичными для отладки):
  - _vector_search(question)        → топ-K чанков из Qdrant
  - resolve_entities(names)         → NER-имена → узлы графа
  - get_graph_expansion(...)        → рёбра графа + их чанки
"""


import os
from dotenv import load_dotenv
load_dotenv()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import time
import asyncio
import difflib
import json
import re


from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase

# Модель сообщений: #2 (`retrieve`) отдаёт список Chunk, а адаптер `enrich`
# кладёт их в UserMessage. Импорт подмодуля, а не пакета, чтобы не тянуть
# за собой #0 (intake).
from LLM_app.langgraph.message import Chunk, UserMessage, unique_chunks
# Модель разбора вопроса: json_mode, temperature=0, короткий ответ.
from LLM_app.llm import extract_llm, llm_slot


# --- Настройки (из .env, с дефолтами) ---
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "drugs")
QDRANT_TIMEOUT = float(os.getenv("QDRANT_TIMEOUT", "120"))

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j_for_drugs")

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "intfloat/multilingual-e5-large")

TOP_K_CHUNKS = int(os.getenv("TOP_K_CHUNKS", "5"))

# [FIX] Общий потолок чанков в промпте: Qdrant (TOP_K_CHUNKS) + граф (GRAPH_TOP_CHUNKS).
# Без него в промпт уходит 11 чанков (3 из Qdrant + 8 из графа), а градер видит
# только первые GRADER_CONTEXT_MAX_CHARS символов и отклоняет корректный ответ
# как «неподтверждённый». См. retrieve().
MAX_TOTAL_CHUNKS = int(os.getenv("MAX_TOTAL_CHUNKS", "6"))

# Векторная ветка. #2 гибридный: Qdrant ищет по смыслу вопроса, граф — по
# связям сущностей. RAG_USE_VECTOR=0 оставляет только графовую ветку.
RAG_USE_VECTOR = os.getenv("RAG_USE_VECTOR", "1").strip().lower() not in {"0", "false", "no", "off"}

# Все типы связей схемы — единственный список на весь модуль: им проверяется
# ответ модели (#1) и им же задаётся обход «по всем типам», когда тип не
# определён (#2).
RELATION_TYPES = ("CAUSES", "CONTAINS", "INTERACTS_WITH", "TREATS")
# Лимит рёбер, когда тип связи не определён и обходятся все четыре типа.
GRAPH_FALLBACK_LIMIT = int(os.getenv("GRAPH_FALLBACK_LIMIT", "10"))
# Потолок сущностей из одного вопроса: больше всё равно не удержать в графе.
MAX_ENTITIES = 5

# MAX_GRAPH_EDGES объявлен ниже, сразу после DEPTH_QUOTA: его дефолт — сумма
# квот по глубинам, а не независимое число (иначе параметр вводит в заблуждение).


# --- Ленивая инициализация ---
_embed_model = None
_qdrant = None
_neo4j_driver = None


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        print("📦 Загрузка модели эмбеддингов (ONNX, local)...")
        _embed_model = SentenceTransformer(
            EMBED_MODEL_NAME,
            local_files_only=True,
        )
    return _embed_model


def get_qdrant():
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(url=QDRANT_URL, timeout=QDRANT_TIMEOUT)
    return _qdrant


def get_neo4j():
    global _neo4j_driver
    if _neo4j_driver is None:
        _neo4j_driver = GraphDatabase.driver(
            NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
        )
    return _neo4j_driver


# ---------------------------------------------------------------------------
# 1. Разбор вопроса (схема #1): сущности + типы связей
#
# Один вызов модели отвечает на два вопроса сразу:
#   * какие узлы графа упомянуты (канонические английские имена);
#   * какие связи между ними нужны, чтобы ответить.
#
# Разделять это на два вызова незачем: оба ответа читаются из одного JSON,
# а второй вызов — это ещё 1–2 секунды на каждом ходе.
# ---------------------------------------------------------------------------
QUERY_PROMPT = """\
Ты — экстрактор для медицинского графа знаний по лекарственным препаратам.
Твоя задача: по вопросу пользователя вернуть
  1) УЗЛЫ  — сущности вопроса в виде канонических английских имён из графа;
  2) РЁБРА — какие типы связей между этими узлами нужны, чтобы ответить.

Отвечай ТОЛЬКО валидным JSON, без пояснений и без markdown.

=== ФОРМАТ ОТВЕТА ===
{{"entities": ["...", "..."], "relation_types": ["...", "..."]}}

=== УЗЛЫ (entities) ===
Правила:
- Только английские имена в единственном числе, в нижнем регистре: "sertraline", "depression".
- Русское название, косвенный падеж, бренд или опечатка → всё равно верни каноническое
  английское имя: "сертралина", "Золофт", "sertralin" → "sertraline".
- Разговорное → медицинский термин: "побочки" → это не узел, это тип ребра;
  "болит голова" → "headache"; "плохое настроение" → "depressed mood".
- Если пользователь говорит о КЛАССЕ препаратов, верни имя класса, а не отдельный препарат:
  "СИОЗС", "антидепрессанты", "нейролептики" → "selective serotonin reuptake inhibitors",
  "antidepressant", "antipsychotic drug".
- Не выдумывай сущности, которых нет в вопросе. Контекст и «достройку» не добавляй.
- Максимум 5 сущностей. Если сущностей нет — пустой список.

Что реально есть в графе (примеры настоящих имён, используй именно такой вид):
  препараты:      sertraline, paroxetine, venlafaxine, duloxetine,
                  escitalopram, bupropion, tramadol, warfarin, metoprolol,
                  linezolid, mefloquine
  вещества:       alcohol, st john's wort, tryptophan, activated charcoal
  классы:         selective serotonin reuptake inhibitors,
                  serotonin and norepinephrine reuptake inhibitors,
                  tricyclic antidepressant, monoamine oxidase inhibitor,
                  irreversible monoamine oxidase inhibitor, antidepressant,
                  neuroleptic, nonsteroidal anti-inflammatory drug
  болезни:        depression, major depressive disorder, anxiety disorder,
                  generalized anxiety disorder, panic disorder,
                  obsessive-compulsive disorder, social anxiety disorder,
                  post-traumatic stress disorder, pregnancy,
                  renal impairment, hepatic impairment
  симптомы:       panic attack, sleep disturbance, depressed mood
  побочки:        nausea, vomiting, tremor, headache, serotonin syndrome,
                  hyponatremia, suicidal ideation, sexual dysfunction

=== РЁБРА (relation_types) ===
Четыре типа, можно вернуть несколько:

1. "TREATS" — препарат или класс ЛЕЧИТ болезнь/симптом (показание).
   Нужен, когда спрашивают: чем лечить, помогает ли, показания, эффективность.
2. "CAUSES" — препарат или класс ВЫЗЫВАЕТ побочку, симптом или состояние.
   Нужен, когда спрашивают: побочные эффекты, вред, риски, можно ли при беременности.
3. "INTERACTS_WITH" — взаимодействие двух препаратов/веществ/классов.
   Нужен, когда спрашивают: можно ли вместе, совместимость, одновременный приём.
4. "CONTAINS" — иерархия: класс ⊃ препарат, класс ⊃ класс.
   Нужен, когда спрашивают: к какому классу относится, что входит в группу,
   какие препараты этой группы.

Если вопрос общий («расскажи про варфарин», «что это за препарат») — верни все четыре типа.
Если вопрос вообще не про лекарства — верни пустые списки.

=== ПРИМЕРЫ (реальные пары из графа) ===

Вопрос: Можно ли пить алкоголь с пароксетином?
Ответ: {{"entities": ["alcohol", "paroxetine"], "relation_types": ["INTERACTS_WITH"]}}

Вопрос: Какие побочки у сертралина?
Ответ: {{"entities": ["sertraline"], "relation_types": ["CAUSES"]}}

Вопрос: Чем лечат депрессию?
Ответ: {{"entities": ["depression"], "relation_types": ["TREATS"]}}

Вопрос: Можно ли принимать сертралин при беременности?
Ответ: {{"entities": ["sertraline", "pregnancy"], "relation_types": ["CAUSES"]}}

Вопрос: К какому классу относится венлафаксин?
Ответ: {{"entities": ["venlafaxine"], "relation_types": ["CONTAINS"]}}

Вопрос: Какие препараты входят в группу СИОЗС?
Ответ: {{"entities": ["selective serotonin reuptake inhibitors"], "relation_types": ["CONTAINS"]}}

Вопрос: Какие побочные эффекты у СИОЗС?
Ответ: {{"entities": ["selective serotonin reuptake inhibitors"], "relation_types": ["CAUSES"]}}

Вопрос: Что будет, если вместе принимать зверобой и венлафаксин?
Ответ: {{"entities": ["st john's wort", "venlafaxine"], "relation_types": ["INTERACTS_WITH"]}}

Вопрос: Можно ли совместно принимать дулоксетин и трамадол?
Ответ: {{"entities": ["duloxetine", "tramadol"], "relation_types": ["INTERACTS_WITH"]}}

Вопрос: Чем лечат паническое расстройство?
Ответ: {{"entities": ["panic disorder"], "relation_types": ["TREATS"]}}

Вопрос: Расскажи про эсциталопрам.
Ответ: {{"entities": ["escitalopram"], "relation_types": ["TREATS", "CAUSES", "INTERACTS_WITH", "CONTAINS"]}}

Вопрос: Привет, как дела?
Ответ: {{"entities": [], "relation_types": []}}

=== ВОПРОС ПОЛЬЗОВАТЕЛЯ ===
{question}

=== JSON ===
"""


def _first_json_object(text: str) -> str:
    """
    Достаёт первый ПОЛНЫЙ JSON-объект из ответа модели (на случай лишнего текста).

    Сканируем с балансом фигурных скобок, игнорируя скобки внутри строк и
    экранированные символы. Поэтому два объекта подряд ({"a": 1}{"b": 2})
    дают ровно первый, а не склейку от первой "{" до последней "}" (как было
    с rfind — тогда json.loads падал и возвращался пустой результат).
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

    # Незакрытый объект — считаем мусором (parse_query_response вернёт empty).
    return ""


def parse_query_response(text: str) -> dict:
    """
    Разбор ответа модели. Всегда возвращает {"entities": [...], "relation_types": [...]}.

    Мусор и ошибки → пустые списки: пайплайн продолжает работу, просто без
    графа. Модель иногда отдаёт сущности словарями ({"name": ...}) или типы
    строкой вместо списка — оба случая чиним здесь, а не в вызывающем коде.
    """
    empty = {"entities": [], "relation_types": []}
    raw = _first_json_object(text)
    if not raw:
        return empty

    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return empty
    if not isinstance(data, dict):
        return empty

    entities = []
    for e in data.get("entities") or []:
        if isinstance(e, dict):          # модель иногда возвращает {{"name": ...}}
            e = e.get("name") or e.get("canonical") or ""
        e = re.sub(r"\s+", " ", str(e)).strip().lower()
        if e and len(e) > 2 and e not in entities:
            entities.append(e)
        if len(entities) >= MAX_ENTITIES:
            break

    raw_types = data.get("relation_types") or []
    if isinstance(raw_types, str):          # модель иногда отдаёт строку вместо списка
        raw_types = [raw_types]

    types = []
    for t in raw_types:
        t = str(t).strip().upper()
        if t in RELATION_TYPES and t not in types:
            types.append(t)

    return {"entities": entities, "relation_types": types}


# ===========================================================================
# БЛОК #1 — Extract NERS and RELATIONS from last question
# ===========================================================================
async def extract_query(question: str) -> dict:
    """
    #1: узлы и типы рёбер по вопросу.

    Возвращает {"entities": [англ. имена], "relation_types": [типы связей]}.
    Ошибка модели/сети не бросается наружу: пустой ответ означает «граф по
    этому вопросу не строим».

    Пустой entities — легальный результат: вопрос не про препарат (например,
    приветствие). В этом случае #2 не вызывается, вопрос идёт в stash (#3)
    и затем в #4 generate.
    """
    prompt = QUERY_PROMPT.format(question=question)
    try:
        async with llm_slot("extract"):
            resp = await extract_llm.ainvoke(prompt)
        result = parse_query_response(resp.content)
        if not result["entities"] and not result["relation_types"]:
            print(f">>> #1 EXTRACT EMPTY: {question!r} -> {resp.content[:200]!r}")
        return result
    except Exception as e:
        print(f">>> #1 EXTRACT ERROR: {e}")
        return {"entities": [], "relation_types": []}


# ---------------------------------------------------------------------------
# 2. Векторный поиск в Qdrant
# ---------------------------------------------------------------------------
def _vector_search(question: str, top_k: int = TOP_K_CHUNKS) -> list[Chunk]:
    """Топ-K чанков из Qdrant по смыслу вопроса.

    id чанка — id точки Qdrant в виде строки: он же лежит числом в
    `r.chunk_ids` графа, поэтому дедупликация между ветками возможна.
    """
    model = get_embed_model()
    client = get_qdrant()

    query_vector = model.encode(question).tolist()
    hits = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    ).points

    return [
        Chunk(
            id=str(hit.id),
            text=(hit.payload or {}).get("text", ""),
            score=round(float(hit.score), 4),
            document=(hit.payload or {}).get("document", ""),
            section=(hit.payload or {}).get("section", ""),
        )
        for hit in hits
    ]


# ---------------------------------------------------------------------------
# 3. Графовый контекст из Neo4j
#
# Подход: не «эго-сеть найденного препарата» (у сертралина 243 ребра, 182 из
# них побочки), а ПОДГРАФ, ИНДУЦИРОВАННЫЙ сущностями вопроса:
#
#   вопрос → LLM-NER (уже есть) → мягкое сопоставление с узлами графа →
#   рёбра ТОЛЬКО МЕЖДУ найденными узлами (по 1 ребру на пару по умолчанию).
#
# Суперузел перестаёт быть проблемой: для вопроса «сертралин + варфарин»
# в контекст попадёт ребро сертралин↔варфарин, а остальные 242 ребра
# сертралина просто не рассматриваются.
#
# Fallback: если узел один (или между узлами нет рёбер) — берём его эго-сеть,
# но стратифицированно: не более $per_type рёбер каждого типа связи,
# внутри типа — по числу подтверждающих чанков.
# ---------------------------------------------------------------------------
NODE_INDEX_TTL = float(os.getenv("NODE_INDEX_TTL", "600"))
MAX_EDGES_PER_PAIR = int(os.getenv("MAX_EDGES_PER_PAIR", "1"))
MATCH_MIN_SCORE = float(os.getenv("MATCH_MIN_SCORE", "0.7"))

# порядок значимости, если у пары несколько рёбер:
# взаимодействие и лечение отвечают на вопрос точнее, чем таксономия.
PAIR_PRIORITY = {
    "INTERACTS_WITH": 0,
    "TREATS": 1,
    "CAUSES": 2,
    "CONTAINS": 3,
}

# Аббревиатуры, которые NER и пользователи пишут вместо полных названий классов.
ENTITY_ALIASES = {
    "ssri": ["selective serotonin reuptake inhibitors",
             "selective serotonin reuptake inhibitor"],
    "ssris": ["selective serotonin reuptake inhibitors",
              "selective serotonin reuptake inhibitor"],
    "snri": ["serotonin and norepinephrine reuptake inhibitors",
             "serotonin and norepinephrine reuptake inhibitor"],
    "snris": ["serotonin and norepinephrine reuptake inhibitors",
              "serotonin and norepinephrine reuptake inhibitor"],
    "maoi": ["monoamine oxidase inhibitor"],
    "maois": ["monoamine oxidase inhibitor"],
    "tca": ["tricyclic antidepressant"],
    "tcas": ["tricyclic antidepressant"],
    "nsaid": ["nonsteroidal anti-inflammatory drug"],
    "nsaids": ["nonsteroidal anti-inflammatory drug"],
    "antipsychotic": ["antipsychotic drug"],
    # русские аббревиатуры классов
    "сиозс": ["selective serotonin reuptake inhibitors",
              "selective serotonin reuptake inhibitor"],
    "сиозсн": ["serotonin and norepinephrine reuptake inhibitors",
               "serotonin and norepinephrine reuptake inhibitor"],
    "иозс": ["selective serotonin reuptake inhibitors",
             "selective serotonin reuptake inhibitor"],
    "имао": ["monoamine oxidase inhibitor"],
    "тца": ["tricyclic antidepressant"],
    "нпвс": ["nonsteroidal anti-inflammatory drug"],
}

_node_index = {"ts": 0.0, "rows": []}


def _load_node_index(force: bool = True):
    """
    Все узлы графа в память (≈400 узлов — это копейки, кеш на 10 минут).

    В новой схеме имя узла — english_name (уникальный ключ), а name оставлен
    тем же значением для совместимости. aliases (торговые названия, варианты
    написания, развёрнутые аббревиатуры) нужны для мягкого сопоставления:
    вопрос «Алвента» должен находить узел venlafaxine, у которого alventa
    лежит в aliases.

    Примечание: по умолчанию force=True, поэтому кеш NODE_INDEX_TTL фактически
    не используется — индекс запрашивается из Neo4j при каждом вызове. Это
    осознанно (граф маленький, актуальность важнее), но NODE_INDEX_TTL в .env
    тогда вводит в заблуждение. Если нужен кеш — вызывайте force=False.
    """
    now = time.time()
    if not force and _node_index["rows"] and (now - _node_index["ts"]) < NODE_INDEX_TTL:
        return _node_index["rows"]

    query = """
    MATCH (n:Entity)
    RETURN coalesce(n.english_name, n.name, '') AS name,
           coalesce(n.name, n.english_name, '') AS en,
           coalesce(n.type, '')                 AS type,
           coalesce(n.aliases, [])              AS aliases
    """
    with get_neo4j().session() as session:
        rows = [dict(rec) for rec in session.run(query)]

    _node_index["rows"] = rows
    _node_index["ts"] = now
    return rows


def _lemmatize(name: str) -> str:
    """Привести имя к виду, по которому его можно сравнивать с узлами графа.

    Полноценной морфологии здесь нет и не нужно: NER уже отдаёт английские
    канонические имена. Убираем только то, что даёт ложные «почти совпадения»:

        * регистр и лишние пробелы;
        * притяжательный 's  ("st john's wort" → "st john wort");
        * множественное число: -ies → -y, -es после шипящих, простое -s.

    Если понадобится русская морфология (pymorphy3 / nltk), меняется только
    тело этой функции: остальной код работает с уже нормализованными строками.
    """
    text = re.sub(r"\s+", " ", (name or "").strip().lower())
    if text.endswith("'s"):
        text = text[:-2]
    if text.endswith("ies") and len(text) > 4:
        return text[:-3] + "y"
    if text.endswith(("ses", "xes", "zes", "ches", "shes")) and len(text) > 3:
        return text[:-2]
    if text.endswith("s") and not text.endswith("ss") and len(text) > 3:
        return text[:-1]
    return text


def _match_score(q: str, cand: str) -> float:
    """Мягкое сравнение NER-имени с именем узла: 0..1."""
    if not q or not cand:
        return 0.0
    if q == cand:
        return 1.0
    if set(q.split()) == set(cand.split()):
        return 0.95
    if q in cand or cand in q:
        short, long_ = sorted((len(q), len(cand)))
        return 0.55 + 0.35 * (short / long_)
    return difflib.SequenceMatcher(None, q, cand).ratio() * 0.9


def resolve_entities(english_names, min_score: float = MATCH_MIN_SCORE):
    """
    NER-имена → узлы графа: лемматизация + мягкое сопоставление.

    Порядок уровней: точное совпадение → совпадение набора слов →
    вхождение подстроки → difflib-близость. Сравнение идёт по
    нормализованным строкам (_lemmatize), проверяются name, english_name и
    все aliases узла (бренды, варианты написания, развёрнутые аббревиатуры).

    Возвращает список {"name", "en", "type", "aliases", "score", "query"}.
    """
    if not english_names:
        return []

    rows = _load_node_index()
    resolved, used = [], set()

    for raw in english_names:
        q = _lemmatize(raw)
        if len(q) < 3:
            continue

        # аббревиатуры (ssri, maoi, nsaid…) разворачиваем в полные названия
        candidates = [q] + [_lemmatize(a) for a in ENTITY_ALIASES.get(q, [])]

        best, best_score = None, 0.0
        for r in rows:
            node_variants = [r["name"], r["en"]] + list(r.get("aliases") or [])
            for node_variant in node_variants:
                node_variant = _lemmatize(node_variant)
                if not node_variant:
                    continue
                for cand in candidates:
                    score = _match_score(cand, node_variant)
                    if score > best_score:
                        best, best_score = r, score

        if best is not None and best_score >= min_score and best["name"] not in used:
            used.add(best["name"])
            resolved.append({**best, "score": round(best_score, 2), "query": q})

    return resolved


# ---------------------------------------------------------------------------
# Типизированный обход: тип связи определяется по вопросу, глубина <= 3.
#
# Почему глубина разная по типам (замеры на графе 116 чанков):
#   CAUSES          320 рёбер — у сертралина/дулоксетина это звезда на 100+
#                   побочек, поэтому обходим только 1 шаг: 2–3 шага дают
#                   взрыв «сосед-сосед» без отношения к вопросу;
#   TREATS          43 ребра — плоский список показаний, 3 шага безопасны;
#   CONTAINS          6 рёбер — иерархия классов, короткие цепочки;
#   INTERACTS_WITH  172 ребра — парные связи, 3 шага нужны для цепочек
#                   «препарат → класс → другой препарат».
# ---------------------------------------------------------------------------
GRAPH_MAX_DEPTH = int(os.getenv("GRAPH_MAX_DEPTH", "3"))
GRAPH_TOP_CHUNKS = int(os.getenv("GRAPH_TOP_CHUNKS", "8"))

# Сколько рёбер брать с каждой глубины. Без квоты обход на 2 шага приносит
# десятки рёбер «сосед-сосед», не имеющих отношения к вопросу.
#
# Квота глубины — это БЮДЖЕТ, а не лимит одного типа: внутри глубины он
# делится между запрошенными типами связи (см. _per_type_quota). Раньше
# глубина 1 отдавала все 6 слотов первому типу по PAIR_PRIORITY, и вопрос
# «расскажи про сертралин» (NER возвращает все четыре типа) получал в промпт
# только INTERACTS_WITH — побочки и показания вытеснялись полностью.
DEPTH_QUOTA = {
    1: int(os.getenv("GRAPH_DEPTH1_EDGES", "12")),
    2: int(os.getenv("GRAPH_DEPTH2_EDGES", "4")),
    3: int(os.getenv("GRAPH_DEPTH3_EDGES", "2")),
}

# Минимум рёбер на тип на одной глубине: каждый запрошенный тип должен быть
# представлен, даже если бюджет глубины мал (иначе на вопрос «побочки или
# взаимодействия?» придёт только одна половина ответа).
MIN_EDGES_PER_TYPE = max(1, int(os.getenv("GRAPH_MIN_EDGES_PER_TYPE", "1")))

# Жёсткий потолок рёбер в промпте. rank_edges() физически не отдаст больше,
# чем разрешают DEPTH_QUOTA, поэтому реальный максимум — их сумма
# (по умолчанию 12+4+2 = 18). MAX_GRAPH_EDGES имеет смысл только как более
# СТРОГИЙ лимит; значение выше суммы квот ничего не ограничивает и подрезается,
# чтобы не создавать ложного впечатления настраиваемого параметра.
DEPTH_QUOTA_TOTAL = sum(DEPTH_QUOTA.values())
_raw_max_edges = int(os.getenv("MAX_GRAPH_EDGES", str(DEPTH_QUOTA_TOTAL)))
MAX_GRAPH_EDGES = min(_raw_max_edges, DEPTH_QUOTA_TOTAL)
if _raw_max_edges > DEPTH_QUOTA_TOTAL:
    print(
        f">>> GRAPH LIMIT: MAX_GRAPH_EDGES={_raw_max_edges} подрезан до "
        f"{DEPTH_QUOTA_TOTAL} (сумма DEPTH_QUOTA задаёт реальный потолок)"
    )

TYPE_MAX_DEPTH = {
    "TREATS": 3,
    "INTERACTS_WITH": 3,
    "CONTAINS": 3,
    "CAUSES": 1,
}

INTENT_HINTS = {
    "CAUSES": ("побоч", "нежелат", "вред", "риск", "осложн",
               "безопас", "adverse", "side effect"),
    "INTERACTS_WITH": ("взаимодейств", "совмест", "одновремен", "совместим",
                       "вместе", "комбин", "interact", "алкогол"),
    "TREATS": ("леч", "помога", "показан", "применя",
               "эффективен", "treat", "терапи"),
    "CONTAINS": ("класс", "групп", "входит", "относится", "представител", "class"),
}


def detect_relation_types(question):
    """
    Эвристика по русским подстрокам: какие типы связей нужны для ответа.

    Типы — только актуальной схемы: TREATS / CAUSES / INTERACTS_WITH /
    CONTAINS. Только запасной путь: вызывается, когда типы рёбер вообще не
    переданы (types=None) либо когда NER вернул нераспознанные имена.
    Явный пустой ответ NER ([], «связи не нужны») эвристикой НЕ перебивается:
    иначе ключевые слова сами придумают типы и уведут в граф по вопросу, где
    граф не нужен (см. get_graph_expansion).
    Если интент не распознан — все типы.
    """
    q = (question or "").lower()
    types = {t for t, keys in INTENT_HINTS.items() if any(k in q for k in keys)}
    return types or set(TYPE_MAX_DEPTH)


def normalize_relation_types(types) -> list:
    """
    Приводит relation_types к списку независимо от того, что передал
    вызывающий код: строка, одиночное значение, список/кортеж/множество.

    Единая точка нормализации для всех публичных функций, работающих с
    типами связей (rag.retrieve и будущие блоки #5/#7):
    строка "CAUSES" не должна разбираться по символам, иначе
    подсказка/маршрутизация молча теряются. None → [] (типы не заданы).
    """
    if types is None:
        return []
    if isinstance(types, str):
        return [types]
    if isinstance(types, (list, tuple, set, frozenset)):
        return list(types)
    return [types]          # одиночное значение/неитерируемое


def resolve_relation_types(types, question: str = "") -> set:
    """
    Единая точка принятия решения «идём в граф или нет».

    types=None  — вызывающий код типы не передал (legacy-вызовы без NER):
                  эвристика detect_relation_types(question).
    types=[]    — типы не определены. «Идём по всем типам с лимитом» решает
                  _graph_plan() в retrieve(): сюда пустой список уже не доходит.
    types=[...] — пересечение с известными типами; если модель вернула только
                  нераспознанные имена, страхуемся эвристикой.
    """
    if types is None:
        return detect_relation_types(question)

    types = normalize_relation_types(types)
    resolved = {str(t).strip().upper() for t in types} & set(TYPE_MAX_DEPTH)
    if resolved:
        return resolved
    # Непустой, но полностью нераспознанный список — ремонт эвристикой;
    # пустой список — уважаем ответ NER и не выдумываем типы за модель.
    return detect_relation_types(question) if types else set()


def _query_edges(frontier, types):
    """
    Один шаг обхода: рёбра узлов frontier, только указанных типов.

    Новая схема: узлы :Entity, тип ребра — настоящий тип Neo4j (type(r)),
    поэтому фильтр по типам идёт в WHERE, а не по свойству r.type.
    undirected-паттерн нужен, чтобы находить связи и «в обе стороны»
    (CAUSES и TREATS направлены, INTERACTS_WITH симметричен).
    """
    query = """
    MATCH (n:Entity)-[r]-(m:Entity)
    WHERE coalesce(n.english_name, n.name) IN $names
      AND type(r) IN $types
    WITH DISTINCT r
    RETURN coalesce(startNode(r).english_name, startNode(r).name, '') AS source,
           coalesce(startNode(r).name, '')                            AS source_en,
           type(r)                                                    AS relation,
           coalesce(endNode(r).english_name, endNode(r).name, '')     AS target,
           coalesce(endNode(r).name, '')                              AS target_en,
           coalesce(endNode(r).type, '')                              AS target_type,
           coalesce(r.chunk_ids, [])                                  AS chunk_ids
    """
    with get_neo4j().session() as session:
        return [
            dict(rec) for rec in session.run(
                query, names=list(frontier), types=list(types)
            )
        ]


def _typed_edges(node_names, types, max_depth=GRAPH_MAX_DEPTH):
    """
    Обход в ширину от узлов вопроса. Глубина ограничена отдельно для каждого
    типа связи (TYPE_MAX_DEPTH), поэтому суперузлы по побочкам не взрывают
    выборку. Возвращает рёбра с полями depth и evidence.
    """
    visited = set(node_names)
    frontier = list(node_names)
    collected = {}

    for depth in range(1, max_depth + 1):
        active = {t for t in types if TYPE_MAX_DEPTH.get(t, max_depth) >= depth}
        if not active or not frontier:
            break

        new_frontier = set()
        for r in _query_edges(frontier, active):
            key = (r["source"], r["relation"], r["target"])
            if key in collected:
                continue
            r["depth"] = depth
            # Нормализуем сразу: дальше по коду chunk_ids — только list[int].
            r["chunk_ids"] = normalize_chunk_ids(r.get("chunk_ids"))
            r["evidence"] = len(r["chunk_ids"])
            collected[key] = r
            for n in (r["source"], r["target"]):
                if n not in visited:
                    new_frontier.add(n)

        visited.update(new_frontier)
        frontier = list(new_frontier)

    return list(collected.values())


def _per_type_quota(types, budget, min_per_type=MIN_EDGES_PER_TYPE):
    """
    Делит бюджет глубины между запрошенными типами связи.

    Порядок раздачи остатка — PAIR_PRIORITY (взаимодействие → лечение →
    побочки → иерархия): при бюджете, не кратном числу типов, лишний слот
    получает более значимый тип.

    Если бюджет меньше числа типов, каждый тип всё равно получает
    min_per_type, а типы, на которые бюджета не хватило, в промпт не попадут:
    это осознанный выбор — лучше показать по одному ребру каждого типа, чем
    отдать весь бюджет одному.
    """
    ordered = sorted(types, key=lambda t: PAIR_PRIORITY.get(t, 9))
    if not ordered or budget <= 0:
        return {}

    base, rem = divmod(budget, len(ordered))
    quota = {}
    for i, rel in enumerate(ordered):
        if base:
            quota[rel] = base + (1 if i < rem else 0)
        else:
            quota[rel] = min_per_type if i < budget else 0
    return quota


def rank_edges(edges, seed_names, keep, max_per_pair=MAX_EDGES_PER_PAIR):
    """
    Порядок для промпта: сначала рёбра МЕЖДУ сущностями вопроса, затем по
    близости, затем по значимости типа, затем по числу подтверждающих чанков.

    На каждую глубину — свой БЮДЖЕТ (DEPTH_QUOTA), который дополнительно
    делится между типами связи (_per_type_quota). Это лечит перекос, из-за
    которого один тип (обычно INTERACTS_WITH — он первый в PAIR_PRIORITY)
    забирал все слоты глубины 1, а CAUSES/TREATS в промпт не попадали вовсе.

    Недобранные слоты (когда у типа просто кончились рёбра) отдаются вторым
    проходом остальным типам, поэтому бюджет глубины не «сгорает».

    keep — общий потолок рёбер. Дефолт MAX_GRAPH_EDGES равен сумме DEPTH_QUOTA,
    поэтому обычно именно квоты обрывают выборку; keep срабатывает только если
    задан строже суммы квот.
    """
    # keep=0 должен давать пустой список: проверка len(out) >= keep стоит ПОСЛЕ
    # append, поэтому без этого стража MAX_GRAPH_EDGES=0 (или отрицательный
    # limit) отдавал бы одно ребро вопреки настройке.
    keep = max(0, coerce_int(keep, default=0))
    if not keep:
        return []

    def is_pair(e):
        return e["source"] in seed_names and e["target"] in seed_names

    def priority(e):
        # прямые связи из вопроса -> ближние шаги -> значимость типа -> подтверждённость
        return (
            0 if is_pair(e) else 1,
            e.get("depth", 1),
            PAIR_PRIORITY.get(e["relation"], 9),
            -e.get("evidence", 0),
        )

    ordered_edges = sorted(edges, key=priority)
    out, chosen = [], set()
    pair_counts = {}
    depth_counts = {}
    type_counts = {}
    type_quotas = {}            # depth -> {relation: limit}, считается лениво

    def take(e):
        """
        Принять ребро, если проходят квоты глубины, пары и типа.

        Возвращает True, если ребро добавлено.
        """
        depth = coerce_int(e.get("depth"), default=1)
        rel = e.get("relation", "")
        if depth_counts.get(depth, 0) >= DEPTH_QUOTA.get(depth, 2):
            return False

        if is_pair(e):
            key = frozenset((e["source"], e["target"]))
            if pair_counts.get(key, 0) + 1 > max_per_pair:
                return False
            pair_counts[key] = pair_counts.get(key, 0) + 1
        else:
            # Прямые связи из вопроса квотой по типу не режем: это и есть
            # ответ, ради которого шли в граф.
            quota = type_quotas.get(depth)
            if quota is None:
                depth_types = {
                    x.get("relation", "")
                    for x in ordered_edges
                    if coerce_int(x.get("depth"), default=1) == depth
                }
                # Бюджет глубины не может быть больше общего потолка keep:
                # при MAX_GRAPH_EDGES меньше квоты делим именно keep, иначе
                # один тип успевает занять весь маленький лимит.
                budget = min(DEPTH_QUOTA.get(depth, 2), keep)
                quota = _per_type_quota(depth_types, budget)
                type_quotas[depth] = quota
            limit = quota.get(rel, 0)
            if limit <= 0 or type_counts.get((depth, rel), 0) >= limit:
                return False

        out.append(e)
        chosen.add(id(e))
        depth_counts[depth] = depth_counts.get(depth, 0) + 1
        type_counts[(depth, rel)] = type_counts.get((depth, rel), 0) + 1
        return True

    # Проход 1: сбалансированная выдача (по доле бюджета на каждый тип).
    for e in ordered_edges:
        if len(out) >= keep:
            break
        take(e)

    # Проход 2: добираем недобранное — тип с малым числом рёбер не должен
    # отнимать слоты у типа, у которого рёбер много.
    if len(out) < keep:
        for e in ordered_edges:
            if len(out) >= keep:
                break
            if id(e) in chosen:
                continue
            depth = coerce_int(e.get("depth"), default=1)
            if depth_counts.get(depth, 0) >= DEPTH_QUOTA.get(depth, 2):
                continue
            if is_pair(e):
                key = frozenset((e["source"], e["target"]))
                if pair_counts.get(key, 0) + 1 > max_per_pair:
                    continue
                pair_counts[key] = pair_counts.get(key, 0) + 1
            out.append(e)
            chosen.add(id(e))
            depth_counts[depth] = depth_counts.get(depth, 0) + 1

    return out


def coerce_int(value, default=0):
    """int(value) без исключений: при мусоре возвращает default."""
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else default
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def coerce_chunk_id(value):
    """
    Один chunk_id → int или None (если значение не приводится к целому).

    bool отбрасываем отдельно: True/False — это не идентификаторы чанков.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    s = str(value).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def normalize_chunk_ids(raw):
    """
    Приводит r.chunk_ids из Neo4j к списку int (порядок сохраняется, дубликаты
    убираются).

    Зачем: в графе поле приходит из coalesce(r.chunk_ids, []) и теоретически
    может оказаться не списком (например, строкой "12" — тогда итерация по
    символам дала бы id 1 и 2, или "1,2,3"). Нечисловые значения (UUID-подобные
    id и т.п.) отбрасываются с предупреждением, чтобы один битый факт не ломал
    всю сборку контекста.
    """
    if raw is None:
        return []

    # Не итерируем скаляры/строки: "12" — это один id, а не два.
    if isinstance(raw, (list, tuple, set, frozenset)):
        items = list(raw)
    else:
        items = [raw]

    out, seen, bad = [], set(), []
    for item in items:
        cid = coerce_chunk_id(item)
        if cid is None:
            bad.append(item)
        elif cid not in seen:
            seen.add(cid)
            out.append(cid)

    if bad:
        print(f">>> CHUNK IDS: отброшены нечисловые значения: {bad[:5]}")

    return out


def rank_chunks(edges, top_n=GRAPH_TOP_CHUNKS):
    """Чанк тем важнее, чем больше рёбер к нему ведёт и чем они ближе."""
    weights = {}
    for e in edges:
        w = max(1, 4 - coerce_int(e.get("depth"), default=1))
        for cid in normalize_chunk_ids(e.get("chunk_ids")):
            weights[cid] = weights.get(cid, 0) + w
    return [cid for cid, _ in sorted(weights.items(), key=lambda kv: -kv[1])[:top_n]]


def get_chunks_by_ids(chunk_ids) -> list[Chunk]:
    """Тексты чанков из Qdrant по id (id точки = id чанка).

    Так графовая ветка получает текст: граф знает только `r.chunk_ids`, а
    сам текст лежит в Qdrant. Порядок сохраняется тем, в котором id пришли
    (rank_chunks уже отсортировал их по важности).

    score=0.0 — у графовых чанков нет косинусной близости. При дедупликации
    с векторной веткой побеждает версия с настоящим score.
    """
    ids = normalize_chunk_ids(chunk_ids)
    if not ids:
        return []

    points = get_qdrant().retrieve(
        collection_name=QDRANT_COLLECTION,
        ids=ids,
        with_payload=True,
        with_vectors=False,
    )
    by_id: dict[int, Chunk] = {}
    for p in points:
        pid = coerce_chunk_id(p.id)     # точки с UUID-id сюда не попадают
        if pid is None:
            continue
        payload = p.payload or {}
        by_id[pid] = Chunk(
            id=str(pid),
            text=payload.get("text", ""),
            score=0.0,
            document=payload.get("document", ""),
            section=payload.get("section", ""),
        )
    return [by_id[c] for c in ids if c in by_id]


def get_graph_expansion(
    english_names,
    question: str = "",
    types=None,
    limit: int = MAX_GRAPH_EDGES,
):
    """
    Графовый контекст по вопросу:
      1) NER-имена лемматизируются и мягко сопоставляются с узлами графа;
      2) типы связей берутся из ответа NER (types) — логика решения
         «идём в граф или нет» в resolve_relation_types():
           types=None  — типы не переданы (legacy-вызовы) → эвристика по словам;
           types=[]    — типы не определены → в граф не идём (вызывающий код,
                         которому нужен обход по всем типам, передаёт их явно);
           types=[...] — пересечение с известными типами; если модель вернула
                         только нераспознанные имена, страхуемся эвристикой;
      3) типизированный обход от узлов, глубина <= 3 (у побочек — 1);
      4) рёбра ранжируются, чанки взвешиваются и берётся top-N.

    Возвращает {"entities", "types", "edges", "chunks"}, где chunks — уже
    объекты Chunk (score=0.0: релевантность у графа не косинусная).
    """
    empty = {"entities": [], "types": [], "edges": [], "chunks": []}
    nodes = resolve_entities(english_names)
    if not nodes:
        return empty

    names = [n["name"] for n in nodes]

    types = resolve_relation_types(types, question)
    if not types:
        # NER сказал «рёбер нет» — граф по этому вопросу не нужен.
        print(">>> GRAPH SKIP: NER вернул пустые relation_types — граф не используем")
        return {"entities": nodes, "types": [], "edges": [], "chunks": []}

    # Вопрос про НЕСКОЛЬКО сущностей — это «как они связаны между собой»,
    # глубокий обход тут только добавляет шум «сосед-сосед».
    max_depth = 1 if len(names) >= 2 else GRAPH_MAX_DEPTH

    edges = _typed_edges(names, types, max_depth=max_depth)
    top_edges = rank_edges(edges, set(names), limit)

    # Ранжирование чанков и выборка из Qdrant — в одном try: сбой на «грязных»
    # chunk_ids или недоступный Qdrant не должны ронять весь графовый контекст
    # (рёбра всё равно отдаём).
    try:
        chunk_ids = rank_chunks(edges)
        chunks = get_chunks_by_ids(chunk_ids)
    except Exception as e:
        print(f">>> GRAPH CHUNKS ERROR: {e}")
        chunks = []

    for e in top_edges:
        e.pop("chunk_ids", None)
        e.pop("evidence", None)

    return {
        "entities": nodes,
        "types": sorted(types),
        "edges": top_edges,
        "chunks": chunks,
    }


# ---------------------------------------------------------------------------
# 4. Обогащение вопроса: блок #2 целиком
# ---------------------------------------------------------------------------
def _graph_plan(relation_types: list[str]) -> tuple[list[str], int]:
    """Решить, какие типы связей обходить и сколько рёбер брать.

    Тип определён — обходим только его (это прямой ответ на вопрос) и берём
    MAX_GRAPH_EDGES рёбер.

    Тип не определён — по условию идём по всем четырём типам, но с более
    строгим лимитом GRAPH_FALLBACK_LIMIT: «все типы» на суперузле вроде
    сертралина иначе заваливают контекст случайными связями.
    """
    if relation_types:
        return list(relation_types), MAX_GRAPH_EDGES
    return list(RELATION_TYPES), GRAPH_FALLBACK_LIMIT


# ===========================================================================
# БЛОК #2 — Enrich question with rag context (Qdrant + Neo4j)
# ===========================================================================
async def retrieve(
    question: str,
    entities: list[str],
    relation_types: list[str],
) -> list[Chunk]:
    """#2: найти чанки по вопросу и сущностям из #1.

    Вход:
        question        — текст вопроса;
        entities        — канонические имена из #1;
        relation_types  — типы связей из #1 (пустой список = все типы).

    Выход: чанки без дублей, не больше MAX_TOTAL_CHUNKS.

    По схеме #2 выполняется только при непустых entities: если #1 не нашёл
    сущностей, вопрос сразу идёт в stash (#3), а затем в #4 generate.
    Страховка ниже нужна, чтобы случайный вызов не сломал это правило.
    """
    if not entities:
        print(">>> #2 SKIP: entities пуст — вопрос идёт в stash (#3) без чанков")
        return []

    started = time.time()

    # Векторная ветка — сразу в поток: клиент Qdrant синхронный, а модель
    # эмбеддингов считает на CPU. Пока она считает, обходим граф.
    vector_task = (
        asyncio.create_task(asyncio.to_thread(_vector_search, question))
        if RAG_USE_VECTOR
        else None
    )

    # Графовая половина: нужны имена, которые можно сопоставить с узлами.
    types, limit = _graph_plan(relation_types)
    graph = {"entities": [], "types": [], "edges": [], "chunks": []}
    try:
        graph = await asyncio.to_thread(
            get_graph_expansion, entities, question, types, limit
        )
    except Exception as exc:
        print(f">>> #2 GRAPH ERROR: {exc}")

    vector_chunks: list[Chunk] = []
    if vector_task is not None:
        try:
            vector_chunks = await vector_task
        except Exception as exc:
            print(f">>> #2 QDRANT ERROR: {exc}")

    # Дедупликация по id точки Qdrant: один и тот же чанк приходит из обеих
    # веток. Векторные идут первыми, поэтому при совпадении остаётся версия
    # с настоящим score (у графовых он 0.0).
    unique = unique_chunks(vector_chunks + graph["chunks"])
    chunks = unique[:MAX_TOTAL_CHUNKS]

    matched = [node["name"] for node in graph["entities"]]
    print(
        f">>> #2 GRAPH: matched={matched} types={graph['types']} "
        f"edges={len(graph['edges'])} chunks={len(graph['chunks'])}\n"
        f">>> #2 CHUNKS: vector={len(vector_chunks)} "
        f"graph={len(graph['chunks'])} -> unique={len(unique)} "
        f"-> kept={len(chunks)} (limit={MAX_TOTAL_CHUNKS}, "
        f"{time.time() - started:.2f}s)"
    )
    return chunks


async def enrich(message: UserMessage, query: dict | None = None) -> UserMessage:
    """#2 целиком для `UserMessage`: #1 (если не передан) + `retrieve`.

    Канонический блок #2 — `retrieve`: он чистый и возвращает только чанки.
    Этот адаптер нужен коду, который работает с сообщением.

    При пустых entities #2 не выполняется: сообщение получает пустые chunks
    и уходит в stash (#3) как есть. Это ветка «No NERS → сразу с stash»,
    из которой #4 отвечает на приветствие или другой вопрос без препаратов.
    """
    question = message.text.strip()

    if query is None:
        query = await extract_query(question)

    entities = query.get("entities") or []
    relation_types = query.get("relation_types") or []
    message.update(entities=entities, relation_types=relation_types)

    print(
        f">>> #1 EXTRACT: entities={entities} "
        f"types={relation_types or '— (все типы)'}"
    )

    if not entities:
        message.update(chunks=[])
        print(">>> #2 SKIP: NER не нашёл сущностей — вопрос идёт в stash (#3)")
        return message

    message.update(chunks=await retrieve(question, entities, relation_types))
    return message
