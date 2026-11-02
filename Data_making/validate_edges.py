# Data_making/validate_edges.py
"""
Проверка edges.json без обращения к API и без записи в Neo4j.

Что проверяется:
  1. Все source/target существуют в canonical_nodes.json.
  2. Типы в ребре совпадают с типами нод.
  3. Предикат совместим с типами source/target (матрица extract_edges).
  4. chunk_ids не пусты и существуют в Qdrant.
  5. confidence = числу chunk_ids.
  6. Хотя бы одна quote — точная подстрока английского текста одного из
     chunk_ids ребра.
  7. Нет дублей (source, predicate, target) и симметричных дублей
     INTERACTS_WITH.
  8. TREATS подтверждён индикационной цитатой (edge_filters.is_indication_evidence):
     раздел «Показания к применению» или предложение с маркером показания.
     Всё остальное — ошибка, которую чинит filter_edges.py.
  9. Ноды из node_filters.DROP_NODES не должны присутствовать в файлах.
 10. Сколько нод осталось вообще без рёбер.

Запуск:
  .venv\\Scripts\\python.exe Data_making/validate_edges.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge_filters import is_indication_evidence  # noqa: E402
from node_filters import drop_reason  # noqa: E402
from test_extract_nodes import load_chunks, norm_space  # noqa: E402

BASE = Path(__file__).resolve().parent
NODES_FILE = BASE / "canonical_nodes.json"
EDGES_FILE = BASE / "edges.json"

MATRIX = {
    "CONTAINS": ({"drug_class"}, {"drug", "drug_class"}),
    "TREATS": ({"drug", "drug_class"}, {"condition", "symptom"}),
    "CAUSES": ({"drug", "drug_class"}, {"side_effect", "symptom", "condition"}),
    "INTERACTS_WITH": (
        {"drug", "substance", "drug_class"},
        {"drug", "substance", "drug_class"},
    ),
}


def add(issues: dict, kind: str, detail) -> None:
    issues[kind].append(detail)


def main() -> int:
    nodes = json.loads(NODES_FILE.read_text(encoding="utf-8"))["nodes"]
    payload = json.loads(EDGES_FILE.read_text(encoding="utf-8"))
    edges = payload.get("edges") or []
    chunks = {c["id"]: c for c in load_chunks()}

    issues: dict[str, list] = defaultdict(list)

    # Ноды, вырезанные node_filters, не должны оставаться в файлах: иначе
    # load_graph молча не создаст ребро (MATCH не найдёт ноду), а граф
    # потеряет факт без единого сообщения об ошибке.
    dropped_present = sorted(name for name in nodes if drop_reason(name))
    if dropped_present:
        add(issues, "dropped_nodes_present", dropped_present)

    for edge in edges:
        src = edge.get("source")
        dst = edge.get("target")
        pred = edge.get("predicate")

        if src not in nodes or dst not in nodes:
            add(issues, "missing_node", (src, pred, dst))
            continue

        src_type = nodes[src]["type"]
        dst_type = nodes[dst]["type"]
        if src_type != edge.get("source_type") or dst_type != edge.get("target_type"):
            add(
                issues,
                "type_mismatch",
                (src, src_type, edge.get("source_type"), dst, dst_type, edge.get("target_type")),
            )

        allowed_src, allowed_dst = MATRIX[pred]
        if src_type not in allowed_src or dst_type not in allowed_dst:
            add(issues, "matrix_violation", (pred, src, src_type, dst, dst_type))

        chunk_ids = edge.get("chunk_ids") or []
        if not chunk_ids:
            add(issues, "no_chunks", (src, pred, dst))
        if int(edge.get("confidence") or 0) != len(chunk_ids):
            add(issues, "bad_confidence", (src, pred, dst, edge.get("confidence"), len(chunk_ids)))

        missing_chunks = [cid for cid in chunk_ids if cid not in chunks]
        if missing_chunks:
            add(issues, "missing_chunks", (src, pred, dst, missing_chunks[:5]))

        quotes = [q for q in (edge.get("quotes") or []) if q]
        if not quotes:
            add(issues, "no_quotes", (src, pred, dst))
        else:
            found = any(
                norm_space(q) in norm_space(chunks[cid]["english_text"])
                for q in quotes
                for cid in chunk_ids
                if cid in chunks
            )
            if not found:
                add(issues, "quote_not_in_chunks", (src, pred, dst, quotes[:2]))

        # TREATS обязан опираться на индикационную цитату. Проверяем каждую
        # пару (чанк, цитата): достаточно одной, где сработал раздел
        # «Показания к применению» или маркер показания в предложении.
        if pred == "TREATS":
            sections = sorted(
                {chunks[cid]["section"] for cid in chunk_ids if cid in chunks}
            )
            confirmed = any(
                is_indication_evidence(
                    chunks[cid].get("section") or "",
                    norm_space(chunks[cid].get("english_text") or ""),
                    norm_space(q),
                )
                for cid in chunk_ids
                if cid in chunks
                for q in quotes
            )
            if not confirmed:
                add(
                    issues,
                    "treats_without_indication",
                    (src, dst, sections, (quotes[0] if quotes else "")[:120]),
                )

    # дубли
    keys = Counter((e["source"], e["predicate"], e["target"]) for e in edges)
    for key, count in keys.items():
        if count > 1:
            add(issues, "duplicate_edge", (key, count))

    interacts = {
        frozenset((e["source"], e["target"]))
        for e in edges
        if e["predicate"] == "INTERACTS_WITH"
    }
    interacts_total = sum(1 for e in edges if e["predicate"] == "INTERACTS_WITH")
    if interacts_total != len(interacts):
        add(issues, "symmetric_duplicates", interacts_total - len(interacts))

    # изолированные ноды
    used = {e["source"] for e in edges} | {e["target"] for e in edges}
    isolated = [name for name in nodes if name not in used]
    isolated_by_type = Counter(nodes[name]["type"] for name in isolated)

    # --- отчёт ---
    print("=" * 100)
    print("ПРОВЕРКА edges.json")
    print("=" * 100)
    print(f"рёбер:            {len(edges)}")
    print(f"уникальных ключей:{len(keys)}")
    print(f"нод:              {len(nodes)}")
    print(f"нод без рёбер:    {len(isolated)}")
    print()
    print("по предикатам:")
    for pred, count in Counter(e["predicate"] for e in edges).most_common():
        print(f"  {pred:<16} {count}")
    print("по типам source:")
    for typ, count in Counter(e["source_type"] for e in edges).most_common():
        print(f"  {typ:<16} {count}")

    print()
    if not issues:
        print("✅ Структурных нарушений не найдено")
    else:
        print("--- НАРУШЕНИЯ ---")
        for kind, items in issues.items():
            print(f"\n{kind}: {len(items)}")
            for item in items[:12]:
                print(f"  {item}")

    print()
    print(f"--- НОДЫ БЕЗ РЁБЕР ПО ТИПАМ (всего {len(isolated)}) ---")
    for typ, count in isolated_by_type.most_common():
        print(f"  {typ:<14} {count}")

    suspicious = issues.get("treats_without_indication", [])
    if suspicious:
        print()
        print(f"--- TREATS БЕЗ ИНДИКАЦИОННОЙ ЦИТАТЫ (первые 20 из {len(suspicious)}) ---")
        for src, dst, sections, quote in suspicious[:20]:
            print(f"  {src} → {dst}: {sections}")
            print(f"    quote: {quote}")
        print("  → лечится запуском: python Data_making/filter_edges.py")

    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(main())
