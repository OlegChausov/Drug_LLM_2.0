# Data_making/canonicalize_nodes.py
"""
Канонизация извлечённых нод через DeepSeek API.

Вход : Data_making/node_cache/*.json (сырые результаты извлечения по чанкам)
Выход: Data_making/canonical_nodes.json — канонические ноды + mapping raw→canonical

Что делает:
  1. Агрегирует сырые ноды из кеша (имя, тип, чанки, документы).
  2. Сортирует так, чтобы варианты одного понятия шли рядом (canon_key),
     и режет на батчи.
  3. Для каждого батча просит DeepSeek: каноническое имя, тип, drop.
     Ответы кешируются в Data_making/canonical_cache (повторный запуск бесплатен).
  4. Если батч оборвался/вернул не всё — рекурсивно делит его пополам.
  5. Сливает варианты в одну ноду, объединяет чанки/документы, считает конфликты
     типов и разрешает их по разделу листовки.
  6. Вырезает substance-шум из node_filters.DROP_NODES (placebo, food,
     sucrose, 5-hydroxy metabolite, noradrenaline, serotonin); причины
     попадают в filtered_nodes — удаление не бывает молчаливым.
  7. Ничего не пишет в Neo4j и не трогает Qdrant.

Цитаты в итоговый файл НЕ попадают: доказательством для ноды служат chunk_ids,
а сами цитаты остаются в Data_making/node_cache и понадобятся рёбрам.

Запуск:
  .venv\\Scripts\\python.exe Data_making/canonicalize_nodes.py
  .venv\\Scripts\\python.exe Data_making/canonicalize_nodes.py --batch-size 60 --workers 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_nodes import canon_key, load_cache  # noqa: E402
from deepseek_client import (  # noqa: E402
    MODEL,
    DeepSeekError,
    ROOT,
    chat_json,
    usage_report,
)
from merge_brands import find_brand_to_drug, merge_nodes  # noqa: E402
from node_filters import filter_nodes  # noqa: E402
from test_extract_nodes import clean_name, load_chunks, pick_type  # noqa: E402

PROMPT_VERSION = "canon-v1"
CACHE_DIR = Path(__file__).resolve().parent / "canonical_cache"
OUTPUT_FILE = Path(__file__).resolve().parent / "canonical_nodes.json"

CANON_TYPES = {
    "drug",
    "drug_class",
    "condition",
    "symptom",
    "side_effect",
    "substance",
    "enzyme",
    "measurement",
    "procedure",
}

TYPE_ALIASES = {
    "brand": "drug",
    "side effect": "side_effect",
    "side-effect": "side_effect",
    "adverse effect": "side_effect",
    "adverse reaction": "side_effect",
    "drug class": "drug_class",
    "drugclass": "drug_class",
    "active ingredient": "drug",
    "disease": "condition",
    "disorder": "condition",
    "population": "condition",
    "test": "procedure",
    "lab test": "measurement",
    "biomarker": "measurement",
    "indicator": "measurement",
    "therapy": "procedure",
    "medical procedure": "procedure",
}

# При равенстве голосов между батчами: побочка важнее болезни/симптома,
# потому что граф строится вокруг действия препарата.
CANON_TYPE_PRIORITY = [
    "drug", "drug_class", "enzyme", "substance",
    "procedure", "measurement", "side_effect", "condition", "symptom",
]

# Точечные исправления типов, которые не решаются ни голосованием, ни разделом:
# ecg — тест/процедура, а не измерение; qt prolongation — патологическая находка
# (состояние), тогда как измерение — это qt interval. elderly оставляем
# condition: отдельный тип population не оправдал себя (1 нода, 0 рёбер).
TYPE_OVERRIDES = {
    "elderly": "condition",
    "ecg": "procedure",
    "qt prolongation": "condition",
}

SYSTEM_PROMPT = """\
You canonicalize entity names for a drug knowledge graph.
Input is a JSON array: [{"name":"...","type":"...","mentions":N}]

Return ONLY JSON in this exact shape:
{"entities":[{"raw":"...","canonical":"...","type":"...","drop":false,"reason":""}]}

Rules:
1. Exactly one output entry per input entry. "raw" must be copied exactly.
2. "canonical": English, lowercase, singular, standard medical term, no ®/™,
   no severity adjectives (mild/moderate/severe/acute/chronic). Severity is a
   property of the mention, not of the node.
3. Expand abbreviations:
   SSRI → selective serotonin reuptake inhibitors,
   SNRI → serotonin and norepinephrine reuptake inhibitors,
   MAOI → monoamine oxidase inhibitor,
   TCA → tricyclic antidepressant,
   NSAID → nonsteroidal anti-inflammatory drug,
   ADHD → attention deficit hyperactivity disorder.
4. Merge spelling, plural and synonym variants into ONE standard clinical term:
   low blood sodium → hyponatremia, high blood pressure → hypertension,
   rapid heartbeat → tachycardia, shortness of breath → dyspnoea,
   skin rash → rash, sleep disorder → sleep disturbance,
   suicidal thoughts → suicidal ideation.
5. Trade names are NOT separate nodes: map them to the active substance and type
   "drug". "alventa" → "venlafaxine", "duxet" → "duloxetine",
   "sertralin-lf" → "sertraline". The original brand name becomes an alias.
6. Allowed types (use exactly these strings): drug, drug_class,
   condition, symptom, side_effect, substance, enzyme, measurement, procedure.
   - procedure: electroconvulsive therapy, blood test, ecg, exchange transfusion,
     haemoperfusion, forced diuresis, dialysis, anaesthesia, surgery.
   - measurement: lab values and intervals only (inr, blood pressure, qt interval,
     sodium, glucose, creatinine clearance, cholesterol, hba1c, intraocular pressure).
   - enzyme: cyp..., monoamine oxidase.
   - condition: disease/disorder/state (depression, pregnancy, renal impairment, glaucoma).
   - symptom: patient manifestation not caused by the drug.
   - side_effect: adverse reaction caused by the drug.
7. If a concept is caused by the drug, prefer side_effect even if it is also a
   disease name (hyponatremia, serotonin syndrome, hepatitis).
8. drop=true for generic/vague phrases without a stable medical identity:
   "serotonergic agents", "antidiabetic medicine", "blood test", "platelet function",
   "sperm quality", "seizure threshold", "medicine", "drug", "treatment",
   "adverse reaction", "symptom".
   If a class-like phrase has a clear pharmacological class, normalize it instead
   of dropping: "antidiabetic medicines" → "antidiabetic drug",
   "antiplatelet agents" → "antiplatelet drug".
9. Never invent entities. "canonical" must be a normalized form of "raw" or a
   well-known synonym/canonical term for it.
"""


def norm_type(value: str) -> str:
    t = clean_name(value).replace("-", " ")
    t = TYPE_ALIASES.get(t, t)
    return t if t in CANON_TYPES else ""


def cache_key(items: list[dict]) -> str:
    h = hashlib.sha1()
    h.update(PROMPT_VERSION.encode("utf-8"))
    for item in items:
        h.update(f"{item['name']}|{item['type']}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def fallback_mapping(items: list[dict]) -> dict:
    return {
        item["name"]: {
            "canonical": item["name"],
            "type": item["type"],
            "drop": False,
            "reason": "fallback (модель не вернула ответ для этой ноды)",
        }
        for item in items
    }


def parse_mapping(data: dict, items: list[dict]) -> tuple[dict, int]:
    """Разбирает ответ модели; возвращает (mapping, число невалидных записей)."""
    allowed_raw = {item["name"]: item for item in items}
    mapping: dict = {}
    invalid = 0

    for entry in data.get("entities") or []:
        if not isinstance(entry, dict):
            invalid += 1
            continue

        raw = clean_name(entry.get("raw"))
        if raw not in allowed_raw or raw in mapping:
            invalid += 1
            continue

        drop = bool(entry.get("drop"))
        canonical = clean_name(entry.get("canonical")) or raw
        typ = norm_type(entry.get("type")) or allowed_raw[raw]["type"]
        if not typ:
            invalid += 1
            continue

        mapping[raw] = {
            "canonical": canonical,
            "type": typ,
            "drop": drop,
            "reason": str(entry.get("reason") or "")[:200],
        }

    return mapping, invalid


def canonicalize_batch(
    items: list[dict],
    *,
    use_cache: bool = True,
    depth: int = 0,
) -> dict:
    """
    Канонизация одного батча с рекурсивным дроблением.

    Дробление нужно из-за двух рисков: ответ модели обрезается по max_tokens,
    либо модель «теряет» часть строк. Делим пополам, пока не получим полный
    mapping или не дойдём до 10 нод.
    """
    key = cache_key(items)
    cache_path = CACHE_DIR / f"{key}.json"

    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached.get("mapping"), dict):
                return cached["mapping"]
        except (OSError, ValueError, TypeError):
            pass

    user_payload = [
        {"name": item["name"], "type": item["type"], "mentions": item["mentions"]}
        for item in items
    ]
    user = json.dumps(user_payload, ensure_ascii=False)

    mapping: dict = {}
    try:
        data = chat_json(SYSTEM_PROMPT, user, max_tokens=8000)
        mapping, invalid = parse_mapping(data, items)
        if invalid:
            print(f"   ⚠ батч {key}: невалидных записей {invalid}")
    except DeepSeekError as exc:
        print(f"   ❌ батч {key}: {str(exc)[:200]}")

    missing = [item for item in items if item["name"] not in mapping]

    if missing and len(items) > 10:
        mid = len(items) // 2
        left, right = items[:mid], items[mid:]
        print(f"   ↻ батч {key}: получено {len(mapping)}/{len(items)}, дробим на {len(left)}+{len(right)}")
        left_map = canonicalize_batch(left, use_cache=use_cache, depth=depth + 1)
        right_map = canonicalize_batch(right, use_cache=use_cache, depth=depth + 1)
        mapping.update(left_map)
        mapping.update(right_map)
    elif not mapping:
        print(f"   ⚠ батч {key}: ответа нет, fallback без нормализации")
        mapping = fallback_mapping(items)

    if mapping:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps({"items": items, "mapping": mapping}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, cache_path)
        except OSError as exc:
            print(f">>> CACHE: не удалось сохранить батч {key}: {exc}")

    return mapping


def pick_canon_type(votes: Counter) -> str:
    best = max(votes.values())
    tied = [t for t, c in votes.items() if c == best]
    for typ in CANON_TYPE_PRIORITY:
        if typ in tied:
            return typ
    return tied[0]


ADVERSE_SECTION = "Нежелательные реакции"


def resolve_type_by_section(
    node: dict,
    chunk_sections: dict[int, str],
    current_type: str,
) -> tuple[str, dict]:
    """
    Детерминированно снимает конфликт symptom/side_effect/condition.

    Если большинство чанков ноды — из раздела «Нежелательные реакции», нода
    описывает побочку, даже если модель в части чанков назвала её симптомом
    или болезнью. Для остальных случаев оставляем тип модели: «Меры
    предосторожности» и «Показания» одинаково часто говорят о болезнях и
    симптомах, и автоматический перекос там вреден.
    """
    if current_type not in {"symptom", "side_effect", "condition"}:
        return current_type, {}

    counts = Counter(
        chunk_sections[cid]
        for cid in node["chunks"]
        if cid in chunk_sections and chunk_sections[cid]
    )
    if not counts:
        return current_type, {}

    # При равенстве «Нежелательные реакции» выигрывают: для графа действий
    # препарата это более сильный сигнал, чем общий раздел про отмену/дозы.
    adverse = counts.get(ADVERSE_SECTION, 0)
    if adverse and adverse >= max(counts.values()):
        return "side_effect", dict(counts)
    return current_type, dict(counts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="не писать canonical_nodes.json")
    parser.add_argument("--max-nodes", type=int, default=0, help="ограничить число сырых нод (для теста)")
    args = parser.parse_args()

    raw_nodes, mentions, rejected, used_chunks = load_cache()
    if not raw_nodes:
        print("❌ Кеш извлечения пуст: сначала запустите test_extract_nodes.py")
        return 1

    # id чанка → раздел: нужен для разрешения типов по контексту.
    chunk_sections = {c["id"]: c["section"] for c in load_chunks()}

    items = [
        {
            "name": name,
            "type": pick_type(node["types"]),
            "mentions": len(node["chunks"]),
        }
        for name, node in raw_nodes.items()
    ]

    # Варианты одного понятия должны попасть в один батч: сортируем по
    # нормализованному ключу (число/аббревиатуры/синонимы), затем по частоте.
    items.sort(key=lambda it: (canon_key(it["name"]), -it["mentions"], it["name"]))
    if args.max_nodes:
        items = items[: args.max_nodes]

    batch_size = max(10, args.batch_size)
    batches = [items[i: i + batch_size] for i in range(0, len(items), batch_size)]

    print(f"📦 Сырых нод: {len(items)} (из {len(raw_nodes)}), батчей: {len(batches)}")
    print(f"⚙️  batch_size={batch_size} workers={args.workers} model={MODEL}")
    print()

    mapping: dict = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(canonicalize_batch, batch, use_cache=not args.no_cache): batch
            for batch in batches
        }
        for i, future in enumerate(as_completed(futures), 1):
            batch = futures[future]
            result = future.result()
            mapping.update(result)
            print(f"[{i:>2}/{len(batches)}] батч {len(batch)} нод → {len(result)} записей")

    # --- слияние ---
    canonical: dict[str, dict] = {}
    dropped: dict[str, str] = {}
    type_conflicts: dict[str, dict] = {}

    for raw, mp in mapping.items():
        source = raw_nodes.get(raw)
        if source is None:
            continue

        if mp["drop"]:
            dropped[raw] = mp.get("reason") or "generic/vague"
            continue

        cname = clean_name(mp["canonical"]) or raw
        node = canonical.get(cname)
        if node is None:
            node = canonical[cname] = {
                "type_votes": Counter(),
                "aliases": set(),
                "chunks": set(),
                "documents": set(),
            }

        node["type_votes"][mp["type"]] += 1
        node["aliases"].add(raw)
        node["chunks"] |= set(source["chunks"])
        node["documents"] |= set(source["documents"])

    # raw, для которых модель не вернула запись, — fallback как есть
    for raw, source in raw_nodes.items():
        if raw in mapping:
            continue
        node = canonical.setdefault(
            raw,
            {
                "type_votes": Counter(),
                "aliases": set(),
                "chunks": set(),
                "documents": set(),
            },
        )
        node["type_votes"][pick_type(source["types"])] += 1
        node["aliases"].add(raw)
        node["chunks"] |= set(source["chunks"])
        node["documents"] |= set(source["documents"])

    # --- бренды не остаются нодами: alventa → venlafaxine и т.д. ---
    for node in canonical.values():
        node["type"] = pick_canon_type(node["type_votes"])

    brands_merged = find_brand_to_drug(canonical, [])
    if brands_merged:
        print()
        print("--- БРЕНДЫ СЛИТЫ В ПРЕПАРАТЫ ---")
        for brand, drug in sorted(brands_merged.items()):
            print(f"  {brand} → {drug}")
        merge_nodes(canonical, brands_merged)

        for raw, mp in mapping.items():
            if mp.get("canonical") in brands_merged:
                mp["canonical"] = brands_merged[mp["canonical"]]
                mp["type"] = "drug"

    # --- финальный тип и конфликты ---
    type_resolution: dict[str, dict] = {}
    type_overrides: dict[str, dict] = {}
    for cname, node in canonical.items():
        typ = pick_canon_type(node["type_votes"])
        if len(node["type_votes"]) > 1:
            type_conflicts[cname] = dict(node["type_votes"])

        resolved, section_counts = resolve_type_by_section(node, chunk_sections, typ)
        if resolved != typ:
            type_resolution[cname] = {
                "from": typ,
                "to": resolved,
                "sections": section_counts,
            }
        typ = resolved

        if cname in TYPE_OVERRIDES:
            override = TYPE_OVERRIDES[cname]
            if override != typ:
                type_overrides[cname] = {"from": typ, "to": override}
            typ = override

        node["type"] = typ
        node["mentions"] = len(node["chunks"])
        node["aliases"] = sorted(node["aliases"])
        node["chunks"] = sorted(node["chunks"])
        node["documents"] = sorted(node["documents"])
        del node["type_votes"]

    for brand in brands_merged:
        type_conflicts.pop(brand, None)
        type_resolution.pop(brand, None)
        type_overrides.pop(brand, None)

    # --- substance-шум: placebo/food/sucrose/серотонин и т.п. ---
    # Вырезаем после слияния брендов и разрешения типов, чтобы правила не
    # зависели от порядка шагов. Причины сохраняются в payload, иначе удаление
    # через неделю выглядит как потеря данных.
    canonical, filtered_nodes = filter_nodes(canonical)

    by_type = Counter(node["type"] for node in canonical.values())

    print()
    print("=" * 100)
    print("ИТОГ КАНОНИЗАЦИИ")
    print("=" * 100)
    print(f"сырых нод:        {len(raw_nodes)}")
    print(f"канонических нод: {len(canonical)}")
    print(f"удалено (drop):   {len(dropped)}")
    print(f"слито вариантов:  {len(raw_nodes) - len(canonical) - len(dropped)}")
    print(f"конфликтов типов: {len(type_conflicts)}")
    print(f"исправлено по разделу: {len(type_resolution)}")
    for cname, info in list(type_resolution.items())[:20]:
        print(f"  {cname}: {info['from']} → {info['to']} {info['sections']}")
    print(f"точечных исправлений:  {len(type_overrides)}")
    for cname, info in type_overrides.items():
        print(f"  {cname}: {info['from']} → {info['to']}")
    print(f"вырезано фильтром:     {len(filtered_nodes)}")
    for cname, reason in sorted(filtered_nodes.items()):
        print(f"  {cname}: {reason}")
    print()
    print("по типам:")
    for typ, count in by_type.most_common():
        print(f"  {typ:<12} {count}")

    merge_groups = [
        (cname, node["aliases"])
        for cname, node in canonical.items()
        if len(node["aliases"]) > 1
    ]
    merge_groups.sort(key=lambda x: -len(x[1]))
    print()
    print(f"--- СЛИЯНИЯ (первые 40 из {len(merge_groups)}) ---")
    for cname, aliases in merge_groups[:40]:
        print(f"  {cname}: {', '.join(aliases)}")

    print()
    print(f"--- DROP (первые 40 из {len(dropped)}) ---")
    for raw, reason in list(dropped.items())[:40]:
        print(f"  {raw}: {reason[:100]}")

    if type_conflicts:
        print()
        print(f"--- КОНФЛИКТЫ ТИПОВ (первые 30 из {len(type_conflicts)}) ---")
        for cname, votes in list(type_conflicts.items())[:30]:
            print(f"  {cname}: {votes}")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prompt_version": PROMPT_VERSION,
        "model": MODEL,
        "source": {
            "chunks": len(used_chunks),
            "raw_nodes": len(raw_nodes),
            "valid_mentions": mentions,
            "rejected_by_extraction": rejected,
        },
        "canonical_nodes": len(canonical),
        "dropped": len(dropped),
        "filtered_nodes": filtered_nodes,
        "brands_merged": brands_merged,
        "brand_count": 0,
        "type_distribution": dict(by_type),
        "type_conflicts": type_conflicts,
        "type_resolution": type_resolution,
        "type_overrides": type_overrides,
        "nodes": {
            cname: {
                "type": node["type"],
                "aliases": node["aliases"],
                "mentions": node["mentions"],
                "chunks": node["chunks"],
                "documents": node["documents"],
            }
            for cname, node in sorted(canonical.items())
        },
        "dropped_nodes": dropped,
        "mapping": {raw: mp for raw, mp in sorted(mapping.items())},
    }

    if not args.dry_run:
        OUTPUT_FILE.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print()
        print(f"💾 Сохранено: {OUTPUT_FILE}")

    print()
    print(f"DeepSeek: {usage_report()}")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(main())
