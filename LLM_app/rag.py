# rag.py

"""
RAG-модуль: Qdrant + Neo4j + Ollama.

Схема графа (Data_making/load_graph.py):
  - каждая сущность — узел :Entity с уникальным english_name и меткой типа
    (:Drug, :DrugClass, :Condition, :Symptom, :SideEffect, :Substance,
     :Enzyme, :Measurement, :Procedure);
  - рёбра — настоящие типы: CONTAINS, TREATS, CAUSES, INTERACTS_WITH
    (в старом графе было :RELATION с типом в r.type — этот код с ним
     несовместим, и это осознанно);
  - свойства ребра: chunk_ids, documents, quotes, confidence, fallback.

Функции:
  - retrieve_chunks(question)          → топ-5 чанков из Qdrant
  - extract_drugs_from_chunks(chunks)  → список препаратов из payload
  - get_graph_context(english_names)   → связи из Neo4j по english_name
  - build_context(question)            → синхронная сборка (старая)
  - build_context_async(question)      → гибридная сборка (Qdrant + LLM-NER + Neo4j)
"""


import os
from dotenv import load_dotenv
load_dotenv()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import time
import asyncio
import difflib


from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase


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
# как «неподтверждённый». См. build_context_async().
MAX_TOTAL_CHUNKS = int(os.getenv("MAX_TOTAL_CHUNKS", "6"))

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
# 1. Векторный поиск в Qdrant
# ---------------------------------------------------------------------------
def retrieve_chunks(question: str, top_k: int = TOP_K_CHUNKS):
    """
    Возвращает список чанков из Qdrant, отсортированных по релевантности.
    Каждый чанк: {"document", "section", "text", "score"}
    """
    model = get_embed_model()
    client = get_qdrant()

    query_vector = model.encode(question).tolist()

    results = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    ).points

    chunks = []
    for hit in results:
        p = hit.payload or {}
        chunks.append({
            "document": p.get("document", ""),
            "section": p.get("section", ""),
            "text": p.get("text", ""),
            "score": round(float(hit.score), 4),
        })

    return chunks


# ---------------------------------------------------------------------------
# 2. Извлекаем препараты из найденных чанков (для старого build_context)
# ---------------------------------------------------------------------------
def extract_drugs_from_chunks(chunks):
    """Возвращает список уникальных document'ов из чанков."""
    return list({c["document"] for c in chunks if c["document"]})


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
    NER-имена → узлы графа, мягкое сопоставление.
    Порядок уровней: точное совпадение → совпадение набора слов →
    вхождение подстроки → difflib-близость.
    Проверяются name, english_name и все aliases узла (бренды, падежи,
    развёрнутые аббревиатуры).
    Возвращает список {"name", "en", "type", "aliases", "score", "query"}.
    """
    if not english_names:
        return []

    rows = _load_node_index()
    resolved, used = [], set()

    for raw in english_names:
        q = (raw or "").strip().lower()
        if len(q) < 3:
            continue

        # аббревиатуры (ssri, maoi, nsaid…) разворачиваем в полные названия
        candidates = [q] + ENTITY_ALIASES.get(q, [])

        best, best_score = None, 0.0
        for r in rows:
            node_variants = [r["name"], r["en"]] + list(r.get("aliases") or [])
            for node_variant in node_variants:
                node_variant = (node_variant or "").lower()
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
    CONTAINS. Только legacy-путь: вызывается, когда типы рёбер вообще не
    переданы (types=None, старый build_context) либо когда NER вернул
    нераспознанные имена. Явный пустой ответ NER ([], «связи не нужны»)
    эвристикой НЕ перебивается: иначе ключевые слова сами придумают типы и
    уведут в граф по вопросу, где граф не нужен (см. get_graph_expansion).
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
    типами связей (rag.resolve_relation_types, chain_lc.build_web_query):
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
    types=[]    — NER явно ответил «связей не нужно» (например, вопрос не про
                  препараты): возвращаем пустое множество, граф не трогаем.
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


def get_chunks_by_ids(chunk_ids):
    """Тексты чанков из Qdrant по id (id точки = id чанка)."""
    ids = normalize_chunk_ids(chunk_ids)
    if not ids:
        return []

    points = get_qdrant().retrieve(
        collection_name=QDRANT_COLLECTION,
        ids=ids,
        with_payload=True,
        with_vectors=False,
    )
    by_id = {}
    for p in points:
        pid = coerce_chunk_id(p.id)     # точки с UUID-id сюда не попадают
        if pid is None:
            continue
        payload = p.payload or {}
        by_id[pid] = {
            "document": payload.get("document", ""),
            "section": payload.get("section", ""),
            "text": payload.get("text", ""),
            "score": 1.0,
            "from_graph": True,
        }
    return [by_id[c] for c in ids if c in by_id]


def get_graph_expansion(
    english_names,
    question: str = "",
    types=None,
    limit: int = MAX_GRAPH_EDGES,
):
    """
    Графовый контекст по вопросу:
      1) NER-имена мягко сопоставляются с узлами графа;
      2) типы связей берутся из ответа NER (types) — логика решения
         «идём в граф или нет» в resolve_relation_types():
           types=None  — типы не переданы (legacy-вызовы) → эвристика по словам;
           types=[]    — NER явно ответил «связи не нужны» → в граф не идём;
           types=[...] — пересечение с известными типами; если модель вернула
                         только нераспознанные имена, страхуемся эвристикой;
      3) типизированный обход от узлов, глубина <= 3 (у побочек — 1);
      4) рёбра ранжируются, чанки взвешиваются и берётся top-N.

    Возвращает {"entities", "types", "edges", "chunks"}.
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


def get_graph_context(
    english_names,
    question: str = "",
    *,
    limit: int = MAX_GRAPH_EDGES,
    types=None,
):
    """
    Совместимость: только рёбра (для старых синхронных вызовов).

    limit и types — ТОЛЬКО keyword-only: иначе легко передать лимит третьим
    позиционным аргументом, который в get_graph_expansion() занят параметром
    types, и молча получить эвристику detect_relation_types() вместо явного
    ответа NER. Итоговое решение «идём в граф или нет» всё равно принимает
    resolve_relation_types(): types=[] здесь так же означает «рёбер нет».
    """
    return get_graph_expansion(
        english_names, question, types=types, limit=limit
    )["edges"]


# ---------------------------------------------------------------------------
# 4a. Синхронная сборка контекста (старая — для ws.py)
# ---------------------------------------------------------------------------
def build_context(question: str):
    """
    Полный RAG-контекст (синхронно):
      - чанки из Qdrant,
      - граф по именам препаратов из чанков (типизированный обход) + его чанки.

    Расхождение с build_context_async (осознанное): NER здесь не вызывается,
    поэтому типы рёбер берутся из эвристики по словам вопроса. Передаём её
    явно (types=...), а не оставляем types=None, чтобы разница с NER-путём
    была видна в коде, а не выводилась из дефолтов.

    Практическое следствие: detect_relation_types() возвращает ВСЕ типы, если
    интент не распознан, и никогда не возвращает пустое множество. Значит этот
    путь идёт в граф всегда — в отличие от build_context_async, где NER может
    ответить relation_types=[] и граф будет пропущен (resolve_relation_types).
    """
    chunks = retrieve_chunks(question)
    drugs = extract_drugs_from_chunks(chunks)
    graph = get_graph_expansion(
        drugs, question, types=detect_relation_types(question)
    )

    # [FIX] Та же защита, что и в async-версии: не отдавать в промпт больше
    # MAX_TOTAL_CHUNKS чанков (иначе градер видит только начало контекста).
    all_chunks = chunks + graph["chunks"]
    seen, merged = set(), []
    for c in all_chunks:
        key = (
            c.get("document", ""),
            c.get("section", ""),
            (c.get("text") or "")[:100],
        )
        if key in seen:
            continue
        seen.add(key)
        merged.append(c)
    merged = merged[:MAX_TOTAL_CHUNKS]

    return {
        "chunks": merged,
        "drugs": drugs,
        "edges": graph["edges"],
    }


# ---------------------------------------------------------------------------
# 4b. Гибридная async сборка (новая — для chain_lc)
# ---------------------------------------------------------------------------
async def build_context_async(question: str, query=None):
    """
    Гибридная сборка контекста:
      - ветка A: Qdrant (retrieve_chunks) — параллельно
      - ветка B: LLM-NER (extract_query) → типизированный обход графа
    Ветки работают параллельно. Чанки графа (по id из рёбер) добавляются
    к чанкам Qdrant, рёбра идут в промпт отдельным блоком.

    query — уже посчитанный NER: либо dict {"entities", "relation_types"},
    либо задача/корутина extract_query(question), запущенная вызывающим кодом.
    В обоих случаях повторный LLM-вызов не выполняется, а поиск в Qdrant
    всё равно идёт параллельно с NER.
    """
    # Ветка A: Qdrant — в отдельном потоке (синхронный клиент)
    chunks_task = asyncio.to_thread(retrieve_chunks, question)

    if query is None:
        from LLM_app.ner import extract_query  # импорт внутри — чтобы избежать циклов

        # Ветка B: LLM — узлы графа + типы рёбер (один вызов, JSON)
        query = extract_query(question)

    if isinstance(query, dict):
        chunks = await chunks_task
    else:
        chunks, query = await asyncio.gather(chunks_task, query)

    entities = query.get("entities") or []
    rel_types = query.get("relation_types") or []

    # Граф: обход по типам рёбер из вопроса, глубина <= 3 (у побочек 1).
    # Сбой графа не должен обнулять уже найденные чанки Qdrant.
    empty_graph = {"entities": [], "types": [], "edges": [], "chunks": []}
    try:
        graph = await asyncio.to_thread(
            get_graph_expansion, entities, question, rel_types
        )
    except Exception as e:
        print(f">>> GRAPH ERROR: {e}")
        graph = dict(empty_graph)

    # [FIX] Ограничение общего числа чанков.
    # Qdrant отдаёт TOP_K_CHUNKS (3), граф добавляет свои (до GRAPH_TOP_CHUNKS=8).
    # Без лимита в промпт уходит 11 чанков, и градер видит только первые
    # GRADER_CONTEXT_MAX_CHARS символов — остальные факты для него не существуют.
    # Дедуп по (document, section, text[:100]) схлопывает пересечения Qdrant/граф.
    all_chunks = chunks + graph["chunks"]
    seen, merged = set(), []
    for c in all_chunks:
        key = (
            c.get("document", ""),
            c.get("section", ""),
            (c.get("text") or "")[:100],   # первые 100 симв. как отпечаток
        )
        if key in seen:
            continue
        seen.add(key)
        merged.append(c)
    merged = merged[:MAX_TOTAL_CHUNKS]

    print(
        f">>> NER: entities={entities} types={rel_types}\n"
        f">>> GRAPH: matched={graph['entities']} types={graph['types']} "
        f"edges={len(graph['edges'])} chunks={len(graph['chunks'])}\n"
        f">>> CHUNKS: qdrant={len(chunks)} graph={len(graph['chunks'])} "
        f"-> merged={len(merged)} (limit={MAX_TOTAL_CHUNKS})"
    )

    return {
        "chunks": merged,
        "entities": entities,          # что извлекла модель
        "relation_types": rel_types,   # какие рёбра запрошены
        "matched": graph["entities"],  # во что это сопоставилось в графе
        "edges": graph["edges"],
    }


# ---------------------------------------------------------------------------
# 5. Формирование контекста для LLM
# ---------------------------------------------------------------------------
def format_context_for_llm(context: dict) -> str:
    """
    Превращает RAG-контекст в текстовый блок данных для промпта.

    Функция НЕ содержит инструкций для модели: все правила (в т.ч. "отвечай
    только по контексту") заданы один раз в chain_lc.SYSTEM_PROMPT, чтобы
    промпт не дублировался и не противоречил сам себе.
    Возвращает "" если контекст пуст — градер в этом случае даёт supported=false.
    """
    chunks = context.get("chunks", [])
    edges = context.get("edges", [])
    if not chunks and not edges:
        return ""

    lines = ["=== КОНТЕКСТ ===", "", "=== ФРАГМЕНТЫ ИНСТРУКЦИЙ ==="]

    for i, c in enumerate(chunks, 1):
        doc = c.get("document", "")
        sec = c.get("section", "")
        text = c.get("text", "")[:800]
        lines.append(f"\n[Фрагмент {i}] Препарат: {doc} | Раздел: {sec}")
        lines.append(text)

    if edges:
        lines.append("")
        lines.append("=== СВЯЗИ ИЗ ГРАФА ЗНАНИЙ ===")
        for e in edges[:30]:
            source = e.get("source", "")
            relation = e.get("relation", "")
            target = e.get("target", "")
            target_type = e.get("target_type", "")
            lines.append(
                f"{source} -[{relation}]-> {target} ({target_type})"
            )

    # Блок ВОПРОС/ОТВЕТ добавляет chain_lc.prompt — здесь только данные.
    return "\n".join(lines)