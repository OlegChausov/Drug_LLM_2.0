# Data_making/merge_brands.py
"""
Слияние Brand-нод в соответствующие Drug-ноды.

Зачем: брендов в корпусе всего три (alventa, duxet, sertralin-lf), они не
образуют полноценную онтологию, но забирают на себя большинство фактов
(листовка говорит «Alventa», а не «venlafaxine»). После слияния:
  - бренд исчезает как нода;
  - его имя и алиасы становятся алиасами препарата;
  - чанки и документы бренда объединяются с препаратом;
  - все рёбра бренда перенаправляются на препарат;
  - CONTAINS бренд→препарат исчезает (после замены это self-loop).

Источник связи бренд→препарат:
  1) ребро CONTAINS brand → drug, если оно есть;
  2) иначе — максимальное пересечение чанков бренда и препарата
     (порог ≥2 и единственный лидер).

Работает локально: ни API, ни Neo4j не трогает. После него нужно перезалить
граф: load_graph.py --wipe.

Запуск:
  .venv\\Scripts\\python.exe Data_making/merge_brands.py
  .venv\\Scripts\\python.exe Data_making/merge_brands.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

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


def find_brand_to_drug(nodes: dict, edges: list[dict]) -> dict[str, str]:
    mapping: dict[str, str] = {}

    for edge in edges:
        if edge.get("predicate") != "CONTAINS":
            continue
        src, dst = edge.get("source"), edge.get("target")
        if (
            nodes.get(src, {}).get("type") == "brand"
            and nodes.get(dst, {}).get("type") == "drug"
        ):
            mapping[src] = dst

    for name, node in nodes.items():
        if node.get("type") != "brand" or name in mapping:
            continue

        scores: list[tuple[int, str]] = []
        for drug_name, drug_node in nodes.items():
            if drug_node.get("type") != "drug":
                continue
            overlap = len(set(node.get("chunks") or []) & set(drug_node.get("chunks") or []))
            if overlap:
                scores.append((overlap, drug_name))

        if not scores:
            continue
        scores.sort(reverse=True)
        best_overlap, best_drug = scores[0]
        second = scores[1][0] if len(scores) > 1 else 0
        if best_overlap >= 2 and best_overlap > second:
            mapping[name] = best_drug

    return mapping


def merge_nodes(nodes: dict, brand_to_drug: dict[str, str]) -> None:
    for brand, drug in brand_to_drug.items():
        brand_node = nodes.get(brand)
        drug_node = nodes.get(drug)
        if brand_node is None or drug_node is None:
            continue

        drug_node["aliases"] = sorted(
            set(drug_node.get("aliases") or [])
            | {brand}
            | set(brand_node.get("aliases") or [])
        )
        drug_node["chunks"] = sorted(
            set(drug_node.get("chunks") or []) | set(brand_node.get("chunks") or [])
        )
        drug_node["documents"] = sorted(
            set(drug_node.get("documents") or []) | set(brand_node.get("documents") or [])
        )
        drug_node["mentions"] = len(drug_node["chunks"])
        del nodes[brand]


def merge_edges(
    edges: list[dict],
    nodes: dict,
    brand_to_drug: dict[str, str],
) -> tuple[list[dict], dict]:
    def canon(name: str) -> str:
        return brand_to_drug.get(name, name)

    merged: dict[tuple[str, str, str], dict] = {}
    dropped_self = 0
    dropped_invalid = 0
    dropped_missing = 0

    for edge in edges:
        src = canon(edge.get("source"))
        dst = canon(edge.get("target"))
        pred = edge.get("predicate")

        if src == dst:
            dropped_self += 1
            continue
        if src not in nodes or dst not in nodes:
            dropped_missing += 1
            continue

        src_type = nodes[src]["type"]
        dst_type = nodes[dst]["type"]
        allowed_src, allowed_dst = MATRIX[pred]
        if src_type not in allowed_src or dst_type not in allowed_dst:
            dropped_invalid += 1
            continue

        if pred == "INTERACTS_WITH" and src > dst:
            src, dst = dst, src
            # ВАЖНО: вместе с именами меняются и типы, иначе source_type
            # остаётся от старого source и валидатор ловит type_mismatch.
            src_type, dst_type = dst_type, src_type

        key = (src, pred, dst)
        target = merged.get(key)
        if target is None:
            target = merged[key] = {
                "source": src,
                "predicate": pred,
                "target": dst,
                "source_type": src_type,
                "target_type": dst_type,
                "chunk_ids": set(),
                "documents": set(),
                "quotes": [],
                "fallback": False,
            }
        else:
            target["source_type"] = src_type
            target["target_type"] = dst_type

        target["chunk_ids"] |= set(edge.get("chunk_ids") or [])
        target["documents"] |= set(edge.get("documents") or [])
        target["fallback"] = target["fallback"] or bool(edge.get("fallback"))

        for quote in edge.get("quotes") or []:
            if quote and quote not in target["quotes"] and len(target["quotes"]) < 3:
                target["quotes"].append(quote)

    result = []
    for edge in merged.values():
        edge["chunk_ids"] = sorted(edge["chunk_ids"])
        edge["documents"] = sorted(edge["documents"])
        edge["confidence"] = len(edge["chunk_ids"])
        result.append(edge)

    result.sort(key=lambda e: (e["predicate"], -e["confidence"], e["source"], e["target"]))

    stats = {
        "dropped_self_loops": dropped_self,
        "dropped_invalid": dropped_invalid,
        "dropped_missing_nodes": dropped_missing,
        "merged_duplicates": len(edges) - len(result) - dropped_self - dropped_invalid - dropped_missing,
    }
    return result, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    nodes_payload = json.loads(NODES_FILE.read_text(encoding="utf-8"))
    edges_payload = json.loads(EDGES_FILE.read_text(encoding="utf-8"))
    nodes = nodes_payload["nodes"]
    edges = edges_payload.get("edges") or []

    node_count_before = len(nodes)
    edge_count_before = len(edges)

    brand_to_drug = find_brand_to_drug(nodes, edges)
    print("--- БРЕНД → ПРЕПАРАТ ---")
    for brand, drug in sorted(brand_to_drug.items()):
        print(f"  {brand} → {drug}")

    merge_nodes(nodes, brand_to_drug)
    merged_edges, stats = merge_edges(edges, nodes, brand_to_drug)

    by_type = Counter(node["type"] for node in nodes.values())
    by_predicate = Counter(edge["predicate"] for edge in merged_edges)

    print()
    print("--- ИТОГ СЛИЯНИЯ ---")
    print(f"нод:   {node_count_before} → {len(nodes)}")
    print(f"рёбер: {edge_count_before} → {len(merged_edges)}")
    print(f"удалено self-loop:     {stats['dropped_self_loops']}")
    print(f"удалено невалидных:    {stats['dropped_invalid']}")
    print(f"удалено без нод:       {stats['dropped_missing_nodes']}")
    print(f"слито дублей:          {stats['merged_duplicates']}")
    print()
    print("по типам нод:")
    for typ, count in by_type.most_common():
        print(f"  {typ:<12} {count}")
    print()
    print("по предикатам:")
    for pred, count in by_predicate.most_common():
        print(f"  {pred:<16} {count}")

    if args.dry_run:
        print("\n⚠ dry-run: файлы не изменены")
        return 0

    nodes_payload["nodes"] = {
        name: {
            "type": node["type"],
            "aliases": node.get("aliases") or [],
            "mentions": node.get("mentions") or len(node.get("chunks") or []),
            "chunks": node.get("chunks") or [],
            "documents": node.get("documents") or [],
        }
        for name, node in sorted(nodes.items())
    }
    nodes_payload["canonical_nodes"] = len(nodes)
    nodes_payload["type_distribution"] = dict(by_type)
    nodes_payload["brands_merged"] = brand_to_drug
    nodes_payload["brand_count"] = 0

    # mapping raw→canonical тоже должен указывать на препарат, а не на бренд.
    for raw, mp in (nodes_payload.get("mapping") or {}).items():
        if mp.get("canonical") in brand_to_drug:
            mp["canonical"] = brand_to_drug[mp["canonical"]]
            mp["type"] = "drug"

    # конфликты/разрешения по брендам больше не имеют смысла
    for field in ("type_conflicts", "type_resolution", "type_overrides"):
        section = nodes_payload.get(field)
        if isinstance(section, dict):
            for brand in brand_to_drug:
                section.pop(brand, None)

    NODES_FILE.write_text(
        json.dumps(nodes_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    edges_payload["edges"] = merged_edges
    edges_payload["edge_count"] = len(merged_edges)
    edges_payload["by_predicate"] = dict(by_predicate)
    edges_payload["brand_merge"] = stats
    edges_payload["brands_merged"] = brand_to_drug
    EDGES_FILE.write_text(
        json.dumps(edges_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"💾 Обновлено: {NODES_FILE.name}, {EDGES_FILE.name}")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(main())
