# Data_making/filter_edges.py
"""
Офлайн-чистка готового edges.json: без API, без Neo4j, только локальные правила.

Что делает:
  1. Удаляет рёбра, у которых source/target отсутствует в canonical_nodes.json
     (после node_filters вырезанные substance-ноды остаются в старом edges.json).
  2. Проверяет TREATS по индикационным цитатам (Data_making/edge_filters.py):
     ребро остаётся, только если хотя бы одна его цитата — из раздела
     «Показания к применению» или из предложения с маркером показания
     («is used to treat», «indicated for», «for the treatment of»…).
  3. Пересчитывает edge_count / by_predicate и пишет отчёт в консоль.

Зачем отдельно от extract_edges.py: TREATS-фильтр нужен на уже собранном
графе (52 ребра → 6 ошибочных), а полный перепрогон извлечения рёбер — это
API-вызовы по 116 чанкам. Тот же фильтр встроен в extract_edges.py и
сработает автоматически на следующем прогоне.

Запуск:
  .venv\\Scripts\\python.exe Data_making/filter_edges.py --dry-run
  .venv\\Scripts\\python.exe Data_making/filter_edges.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge_filters import is_indication_evidence  # noqa: E402
from node_filters import drop_reason  # noqa: E402
from test_extract_nodes import load_chunks, norm_space  # noqa: E402

BASE = Path(__file__).resolve().parent
NODES_FILE = BASE / "canonical_nodes.json"
EDGES_FILE = BASE / "edges.json"
REPORT_FILE = BASE / "output" / "edges_filter_report.txt"


def edge_has_indication(edge: dict, chunks: dict[int, dict]) -> tuple[bool, str]:
    """
    Есть ли у TREATS индикационное доказательство.

    Цитаты в edges.json не привязаны к конкретному chunk_id (модель отдаёт их
    по чанку, а агрегатор складывает в общий список). Поэтому каждую цитату
    ищем во всех чанках ребра — это дешёвая обратная операция (116 чанков,
    нормализованный текст).

    Возвращает (подтверждено, пояснение_для_отчёта).
    """
    chunk_ids = [cid for cid in (edge.get("chunk_ids") or []) if cid in chunks]
    quotes = [norm_space(q) for q in (edge.get("quotes") or []) if q]
    if not chunk_ids:
        return False, "нет чанков ребра"
    if not quotes:
        return False, "нет цитат"

    for cid in chunk_ids:
        chunk = chunks[cid]
        text_en = norm_space(chunk.get("english_text") or "")
        for quote in quotes:
            if is_indication_evidence(chunk.get("section") or "", text_en, quote):
                return True, ""

    sections = sorted({chunks[cid].get("section") or "" for cid in chunk_ids})
    return False, f"разделы={sections}; quote={quotes[0][:110]}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="только отчёт, файл не менять")
    args = parser.parse_args()

    nodes = json.loads(NODES_FILE.read_text(encoding="utf-8"))["nodes"]
    payload = json.loads(EDGES_FILE.read_text(encoding="utf-8"))
    edges = payload.get("edges") or []
    chunks = {int(c["id"]): c for c in load_chunks()}

    kept: list[dict] = []
    dropped_missing: list[dict] = []
    dropped_treats: list[dict] = []

    for edge in edges:
        src, dst, pred = edge.get("source"), edge.get("target"), edge.get("predicate")

        node_reason = drop_reason(src) or drop_reason(dst)
        if node_reason or src not in nodes or dst not in nodes:
            dropped_missing.append(
                {
                    "source": src,
                    "predicate": pred,
                    "target": dst,
                    "reason": node_reason or "нет ноды в canonical_nodes.json",
                }
            )
            continue

        if pred == "TREATS":
            ok, why = edge_has_indication(edge, chunks)
            if not ok:
                dropped_treats.append(
                    {"source": src, "target": dst, "reason": why}
                )
                continue

        kept.append(edge)

    by_predicate = Counter(edge["predicate"] for edge in kept)
    treats_total = sum(1 for edge in edges if edge["predicate"] == "TREATS")

    lines: list[str] = []
    lines.append("=" * 100)
    lines.append("ЧИСТКА edges.json")
    lines.append("=" * 100)
    lines.append(f"рёбер было:                 {len(edges)}")
    lines.append(f"удалено (нет нод/вырезаны): {len(dropped_missing)}")
    lines.append(
        f"удалено TREATS без показаний: {len(dropped_treats)} из {treats_total}"
    )
    lines.append(f"рёбер осталось:             {len(kept)}")
    lines.append("")
    lines.append("по предикатам после чистки:")
    for pred, count in by_predicate.most_common():
        lines.append(f"  {pred:<16} {count}")

    if dropped_missing:
        lines.append("")
        lines.append(f"--- УДАЛЕНО БЕЗ НОД ({len(dropped_missing)}) ---")
        for item in dropped_missing:
            lines.append(
                f"  {item['source']} -[{item['predicate']}]-> {item['target']}: {item['reason']}"
            )

    if dropped_treats:
        lines.append("")
        lines.append(f"--- УДАЛЕНО TREATS БЕЗ ИНДИКАЦИОННОЙ ЦИТАТЫ ({len(dropped_treats)}) ---")
        for item in dropped_treats:
            lines.append(f"  {item['source']} -> {item['target']}")
            lines.append(f"    {item['reason']}")

    report = "\n".join(lines)
    print(report)

    if args.dry_run:
        print("\n⚠ dry-run: edges.json не изменён")
        return 0

    payload["edges"] = kept
    payload["edge_count"] = len(kept)
    payload["by_predicate"] = dict(by_predicate)
    payload["filtered_at"] = datetime.now(timezone.utc).isoformat()
    payload["filter_stats"] = {
        "input_edges": len(edges),
        "dropped_missing_nodes": len(dropped_missing),
        "dropped_treats_without_indication": len(dropped_treats),
        "treats_before": treats_total,
        "output_edges": len(kept),
    }
    payload["filtered_out"] = {
        "missing_nodes": dropped_missing,
        "treats_without_indication": dropped_treats,
    }

    EDGES_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(report + "\n", encoding="utf-8")

    print()
    print(f"💾 Обновлено: {EDGES_FILE}")
    print(f"📄 Отчёт:    {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(main())
