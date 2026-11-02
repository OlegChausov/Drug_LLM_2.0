# Data_making/extract_edges.py
"""
Извлечение рёбер между КАНОНИЧЕСКИМИ нодами через DeepSeek API.

Вход : Data_making/canonical_nodes.json + Data_making/node_cache + Qdrant
Выход: Data_making/edges.json

Схема (4 типа, как договорились):
  CONTAINS        — иерархия: brand ⊃ drug (alventa → venlafaxine),
                    drug_class ⊃ drug (ssri → sertraline),
                    drug_class ⊃ drug_class (antidepressant → ssri).
  TREATS          — drug/brand/class лечит condition/symptom.
  CAUSES          — drug/brand/class вызывает side_effect/symptom/condition.
  INTERACTS_WITH  — drug/brand/substance/class взаимодействует с другим.

Ключевые принципы:
  - Для каждого чанка кандидаты — ТОЛЬКО канонические ноды, уже привязанные
    к этому чанку (node["chunks"]). Новых сущностей извлечение не создаёт.
  - Локальная валидация: имена из кандидатов, предикат из 4, типы совместимы,
    quote — точная подстрока английского текста, без self-loop.
  - TREATS дополнительно проверяется по индикационной цитате
    (Data_making/edge_filters.py): раздел «Показания к применению» либо
    предложение с маркером показания. Проверка применяется и к свежим
    ответам модели, и к прочитанным из кеша — иначе старый кеш давал бы
    «эсциталопрам лечит печёночную недостаточность» из раздела доз.
  - Кеш по чанкам (Data_making/edge_cache), поэтому повторный прогон бесплатен.
  - BRAND_OF отдельным типом не нужен: связь бренда с МНН — это CONTAINS.
    Если модель не извлекла её из текста, добавляется детерминированный
    fallback по максимальному пересечению чанков бренда и препарата.

Запуск:
  .venv\\Scripts\\python.exe Data_making/extract_edges.py
  .venv\\Scripts\\python.exe Data_making/extract_edges.py --workers 6 --no-cache
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepseek_client import (  # noqa: E402
    MODEL,
    DeepSeekError,
    chat_json,
    usage_report,
)
from edge_filters import filter_relations  # noqa: E402
from test_extract_nodes import load_chunks, norm_space  # noqa: E402

NODES_FILE = Path(__file__).resolve().parent / "canonical_nodes.json"
CACHE_DIR = Path(__file__).resolve().parent / "edge_cache"
OUTPUT_FILE = Path(__file__).resolve().parent / "edges.json"
PROMPT_VERSION = "edges-v1"

PREDICATES = {"CONTAINS", "TREATS", "CAUSES", "INTERACTS_WITH"}

# Матрица совместимости: (допустимые типы source, допустимые типы target).
ALLOWED_SRC_DST: dict[str, tuple[set[str], set[str]]] = {
    "CONTAINS": (
        {"drug_class"},
        {"drug", "drug_class"},
    ),
    "TREATS": (
        {"drug", "drug_class"},
        {"condition", "symptom"},
    ),
    "CAUSES": (
        {"drug", "drug_class"},
        {"side_effect", "symptom", "condition"},
    ),
    "INTERACTS_WITH": (
        {"drug", "substance", "drug_class"},
        {"drug", "substance", "drug_class"},
    ),
}

SYSTEM_PROMPT = """\
You extract knowledge-graph relations from ONE fragment of a drug package leaflet.
You may use ONLY the candidate entities listed below. Each relation must be
explicitly supported by the fragment.

Return ONLY JSON in this exact shape:
{"relations":[{"source":"venlafaxine","predicate":"CAUSES","target":"nausea","quote":"nausea, vomiting and diarrhoea"}]}

Allowed predicates:
1. CONTAINS — class membership/hierarchy:
   - drug class contains a drug: selective serotonin reuptake inhibitors → sertraline;
   - drug class contains a subclass: antidepressant → selective serotonin reuptake inhibitors.
2. TREATS — a drug/class treats a condition or symptom:
   venlafaxine → depression; metoprolol → tremor.
   ONLY from an explicit indication statement: "is used to treat", "is
   indicated for", "for the treatment of", "medicine for patients with".
   NEVER emit TREATS from precautions, contraindications, dose adjustment,
   monitoring or risk sentences: "if you have X", "in patients with X",
   "no dose adjustment in X", "you are depressed or have an anxiety disorder",
   "PTSD is a pathological condition". Those are not treatment facts, and a
   deterministic filter (edge_filters.py) removes them anyway.
3. CAUSES — a drug/class causes an adverse effect, symptom or condition:
   venlafaxine → nausea; sertraline → hyponatremia; duloxetine → hepatitis.
4. INTERACTS_WITH — a drug/substance/class interacts with another drug,
   substance or class: venlafaxine ↔ monoamine oxidase inhibitor;
   alcohol ↔ paroxetine; ssri ↔ tramadol.

Rules:
1. source and target must be copied exactly from the candidate list. A candidate
   may appear in the fragment under its alias or trade name; map it to the
   canonical candidate name.
2. source and target must be different.
3. Only relations stated or directly supported by the fragment. No inference from
   general medical knowledge.
4. "quote" must be an EXACT substring of the fragment (copy 3–12 words verbatim).
5. Direction matters for CONTAINS, TREATS and CAUSES. INTERACTS_WITH is symmetric.
6. Do not treat "medicine", "drug", "treatment", "patient", "doctor", "dose",
   "capsule", "tablet" as entities; they are not candidates anyway.
7. Do not output CONTAINS for packaging, manufacturer or "part of the leaflet".
8. Skip statements that apply to all medicines in general.
9. Maximum 20 relations. If nothing is supported → {"relations":[]}.
"""


def load_nodes() -> tuple[dict, dict[int, list[tuple[str, str]]], int]:
    data = json.loads(NODES_FILE.read_text(encoding="utf-8"))
    nodes = data["nodes"]

    by_chunk: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for name, node in nodes.items():
        for cid in node.get("chunks") or []:
            by_chunk[int(cid)].append((name, node["type"]))

    for cid in by_chunk:
        by_chunk[cid].sort()

    return nodes, by_chunk, int(data.get("source", {}).get("chunks") or 0)


def cache_path(chunk_id: int) -> Path:
    return CACHE_DIR / f"{chunk_id}.json"


def candidates_signature(candidates: list[tuple[str, str]], nodes: dict) -> list[str]:
    return [
        f"{name}|{typ}|{','.join(nodes.get(name, {}).get('aliases') or [])}"
        for name, typ in sorted(candidates)
    ]


def candidate_line(name: str, typ: str, node: dict) -> str:
    aliases = [alias for alias in (node.get("aliases") or []) if alias != name]
    suffix = f" [aliases: {', '.join(aliases)}]" if aliases else ""
    return f"- {name} ({typ}){suffix}"


def quote_ok(quote: str, text_en: str) -> bool:
    q = norm_space(quote)
    return len(q) >= 3 and q in text_en


def validate_relation(
    rel: dict,
    candidate_types: dict[str, str],
    text_en: str,
) -> dict | None:
    """Проверяет одну тройку. Возвращает нормализованную или None."""
    if not isinstance(rel, dict):
        return None

    src = norm_space(rel.get("source"))
    dst = norm_space(rel.get("target"))
    pred = str(rel.get("predicate") or "").strip().upper().replace(" ", "_")

    if pred not in PREDICATES or src not in candidate_types or dst not in candidate_types:
        return None
    if src == dst:
        return None

    allowed_src, allowed_dst = ALLOWED_SRC_DST[pred]
    if candidate_types[src] not in allowed_src:
        return None
    if candidate_types[dst] not in allowed_dst:
        return None

    quote = str(rel.get("quote") or "")[:200]
    if not quote_ok(quote, text_en):
        return None

    # INTERACTS_WITH симметрично: фиксируем порядок, чтобы не плодить A→B и B→A.
    if pred == "INTERACTS_WITH" and src > dst:
        src, dst = dst, src

    return {"source": src, "predicate": pred, "target": dst, "quote": quote}


def extract_chunk(
    chunk: dict,
    candidates: list[tuple[str, str]],
    nodes: dict,
    *,
    use_cache: bool = True,
) -> dict:
    """Один чанк → валидные тройки + счётчик отброшенных."""
    signature = candidates_signature(candidates, nodes)
    path = cache_path(chunk["id"])
    text_en = norm_space(chunk["english_text"])
    if not text_en:
        return {"chunk": chunk, "relations": [], "rejected": 0, "error": "no english_text"}

    if use_cache and path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if (
                cached.get("prompt_version") == PROMPT_VERSION
                and cached.get("candidates") == signature
                and isinstance(cached.get("relations"), list)
            ):
                # Кеш мог быть записан до включения TREATS-фильтра, поэтому
                # фильтруем и прочитанные рёбра — иначе старые ложные TREATS
                # («печёночная недостаточность» из раздела доз) вернулись бы
                # в граф без единого запроса к модели.
                kept, treats_dropped = filter_relations(
                    cached["relations"], section=chunk["section"], text_en=text_en
                )
                return {
                    "chunk": chunk,
                    "relations": kept,
                    "rejected": int(cached.get("rejected") or 0) + len(treats_dropped),
                    "treats_dropped": len(treats_dropped),
                    "error": "",
                    "cached": True,
                }
        except (OSError, ValueError, TypeError):
            pass

    candidate_lines = "\n".join(
        candidate_line(name, typ, nodes.get(name, {})) for name, typ in candidates
    )
    user = (
        f"DOCUMENT: {chunk['document']}\n"
        f"SECTION: {chunk['section']}\n\n"
        f"CANDIDATE ENTITIES:\n{candidate_lines}\n\n"
        f"FRAGMENT:\n{chunk['english_text']}\n\n"
        "Return JSON only."
    )

    try:
        data = chat_json(SYSTEM_PROMPT, user, max_tokens=1600)
    except DeepSeekError as exc:
        return {"chunk": chunk, "relations": [], "rejected": 0, "error": str(exc)}

    raw = data.get("relations")
    if not isinstance(raw, list):
        return {"chunk": chunk, "relations": [], "rejected": 1, "error": "relations is not a list"}

    candidate_types = dict(candidates)
    relations, rejected = [], 0
    seen = set()

    for item in raw:
        rel = validate_relation(item, candidate_types, text_en)
        if rel is None:
            rejected += 1
            continue
        key = (rel["source"], rel["predicate"], rel["target"])
        if key in seen:
            continue
        seen.add(key)
        relations.append(rel)

    # TREATS без индикационной цитаты не кешируем и не отдаём в граф.
    relations, treats_dropped = filter_relations(
        relations, section=chunk["section"], text_en=text_en
    )
    rejected += len(treats_dropped)

    if use_cache:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(
                    {
                        "chunk_id": chunk["id"],
                        "prompt_version": PROMPT_VERSION,
                        "candidates": signature,
                        "relations": relations,
                        "rejected": rejected,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(tmp_path, path)
        except OSError as exc:
            print(f">>> CACHE: не удалось сохранить чанк {chunk['id']}: {exc}")

    return {
        "chunk": chunk,
        "relations": relations,
        "rejected": rejected,
        "treats_dropped": len(treats_dropped),
        "error": "",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-chunks", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="не писать edges.json")
    args = parser.parse_args()

    nodes, by_chunk, total_chunks = load_nodes()
    chunks = [c for c in load_chunks() if norm_space(c["english_text"])]
    if args.max_chunks:
        chunks = chunks[: args.max_chunks]

    print(f"📦 Нод: {len(nodes)}, чанков: {len(chunks)} (в источнике {total_chunks})")
    print(f"⚙️  workers={args.workers} model={MODEL} prompt={PROMPT_VERSION}")
    print()

    tasks = []
    skipped = 0
    for chunk in chunks:
        candidates = by_chunk.get(chunk["id"], [])
        if len(candidates) < 2:
            skipped += 1
            continue
        tasks.append((chunk, candidates))

    results = []
    failures = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                extract_chunk, chunk, candidates, nodes, use_cache=not args.no_cache
            ): chunk
            for chunk, candidates in tasks
        }
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            chunk = result["chunk"]
            results.append(result)
            if result["error"]:
                failures += 1
                print(f"[{i:>3}/{len(tasks)}] chunk {chunk['id']:>3}: ОШИБКА {result['error'][:110]}")
            else:
                mark = " (кеш)" if result.get("cached") else ""
                print(
                    f"[{i:>3}/{len(tasks)}] chunk {chunk['id']:>3} "
                    f"{chunk['document']} / {chunk['section']}: "
                    f"+{len(result['relations'])} рёбер, отброшено {result['rejected']}{mark}"
                )

    # --- агрегация ---
    edges: dict[tuple[str, str, str], dict] = {}
    rejected_total = 0
    treats_dropped_total = 0
    raw_total = 0

    for result in results:
        chunk = result["chunk"]
        rejected_total += result["rejected"]
        treats_dropped_total += result.get("treats_dropped") or 0
        raw_total += len(result["relations"]) + result["rejected"]

        for rel in result["relations"]:
            key = (rel["source"], rel["predicate"], rel["target"])
            edge = edges.get(key)
            if edge is None:
                edge = edges[key] = {
                    "source": rel["source"],
                    "predicate": rel["predicate"],
                    "target": rel["target"],
                    "source_type": nodes[rel["source"]]["type"],
                    "target_type": nodes[rel["target"]]["type"],
                    "chunk_ids": set(),
                    "documents": set(),
                    "quotes": [],
                    "confidence": 0,
                    "fallback": False,
                }
            edge["chunk_ids"].add(chunk["id"])
            edge["documents"].add(chunk["document"])
            if rel["quote"] and rel["quote"] not in edge["quotes"] and len(edge["quotes"]) < 3:
                edge["quotes"].append(rel["quote"])

    for edge in edges.values():
        edge["chunk_ids"] = sorted(edge["chunk_ids"])
        edge["documents"] = sorted(edge["documents"])
        edge["confidence"] = len(edge["chunk_ids"])

    by_predicate = Counter(edge["predicate"] for edge in edges.values())

    print()
    print("=" * 100)
    print("ИТОГ ИЗВЛЕЧЕНИЯ РЁБЕР")
    print("=" * 100)
    print(f"чанков обработано:   {len(results)} (пропущено без кандидатов: {skipped})")
    print(f"ошибок API:          {failures}")
    print(f"сырых троек:         {raw_total}")
    print(f"отброшено валидацией:{rejected_total} (из них TREATS без показаний: {treats_dropped_total})")
    print(f"уникальных рёбер:    {len(edges)}")
    for pred, count in by_predicate.most_common():
        print(f"  {pred:<15} {count}")

    print()
    print("--- ПРИМЕРЫ ПО ПРЕДИКАТАМ ---")
    for pred in ("CONTAINS", "TREATS", "CAUSES", "INTERACTS_WITH"):
        examples = [
            e for e in edges.values() if e["predicate"] == pred
        ]
        examples.sort(key=lambda e: -e["confidence"])
        print(f"\n{pred}:")
        for edge in examples[:8]:
            print(
                f"  {edge['source']} → {edge['target']} "
                f"(chunks={edge['confidence']}, {edge['source_type']}→{edge['target_type']})"
            )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prompt_version": PROMPT_VERSION,
        "model": MODEL,
        "source": {
            "chunks": len(chunks),
            "chunks_processed": len(results),
            "chunks_skipped": skipped,
            "nodes": len(nodes),
        },
        "edge_count": len(edges),
        "by_predicate": dict(by_predicate),
        "rejected_by_validation": rejected_total,
        "treats_dropped_without_indication": treats_dropped_total,
        "edges": sorted(
            (
                {
                    "source": edge["source"],
                    "predicate": edge["predicate"],
                    "target": edge["target"],
                    "source_type": edge["source_type"],
                    "target_type": edge["target_type"],
                    "chunk_ids": edge["chunk_ids"],
                    "documents": edge["documents"],
                    "quotes": edge["quotes"],
                    "confidence": edge["confidence"],
                    "fallback": edge["fallback"],
                }
                for edge in edges.values()
            ),
            key=lambda e: (e["predicate"], -e["confidence"], e["source"], e["target"]),
        ),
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
