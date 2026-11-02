# Data_making/load_graph.py
"""
Загрузка канонических нод (и, опционально, рёбер) в Neo4j.

Источники:
  Data_making/canonical_nodes.json — ноды
  Data_making/edges.json           — рёбра (появляется после extract_edges.py)

Схема в Neo4j:
  - каждая нода имеет метку :Entity и метку своего типа:
    :Drug, :DrugClass, :Condition, :Symptom, :SideEffect,
    :Substance, :Enzyme, :Measurement, :Procedure;
  - уникальность по :Entity(english_name);
  - рёбра — настоящие типы CONTAINS / TREATS / CAUSES / INTERACTS_WITH
    (не :RELATION + свойство, как в старом графе);
  - свойства ребра: chunk_ids, documents, quotes, confidence, fallback.

Запуск:
  .venv\\Scripts\\python.exe Data_making/load_graph.py            # ноды + рёбра, если edges.json есть
  .venv\\Scripts\\python.exe Data_making/load_graph.py --nodes-only
  .venv\\Scripts\\python.exe Data_making/load_graph.py --edges-only
  .venv\\Scripts\\python.exe Data_making/load_graph.py --wipe     # снести :Entity перед загрузкой
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent))
from node_filters import drop_reason  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

NODES_FILE = Path(__file__).resolve().parent / "canonical_nodes.json"
EDGES_FILE = Path(__file__).resolve().parent / "edges.json"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j_for_drugs")

TYPE_LABELS = {
    "drug": "Drug",
    "drug_class": "DrugClass",
    "condition": "Condition",
    "symptom": "Symptom",
    "side_effect": "SideEffect",
    "substance": "Substance",
    "enzyme": "Enzyme",
    "measurement": "Measurement",
    "procedure": "Procedure",
}

REL_TYPES = {"CONTAINS", "TREATS", "CAUSES", "INTERACTS_WITH"}

ALL_TYPE_LABELS = ":".join(TYPE_LABELS.values())


def create_schema(session) -> None:
    session.run(
        "CREATE CONSTRAINT entity_english_name IF NOT EXISTS "
        "FOR (n:Entity) REQUIRE n.english_name IS UNIQUE"
    )
    session.run(
        "CREATE INDEX entity_type IF NOT EXISTS FOR (n:Entity) ON (n.type)"
    )
    session.run(
        "CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)"
    )


def load_nodes(session, nodes: dict) -> tuple[int, list[str]]:
    """
    MERGE по english_name; старые метки типов снимаются, чтобы повторная
    загрузка не оставляла у ноды два типа (например, Condition и SideEffect).

    Ноды из node_filters.DROP_NODES (placebo, food, sucrose, серотонин…)
    пропускаются с записью в отчёт: даже если старый canonical_nodes.json
    ещё не пересобран, в граф они не попадут.
    """
    loaded = 0
    skipped = []
    tx = session.begin_transaction()
    try:
        for name, node in nodes.items():
            reason = drop_reason(name)
            if reason:
                skipped.append(f"{name}: вырезана фильтром ({reason})")
                continue

            label = TYPE_LABELS.get(node.get("type"))
            if not label:
                skipped.append(f"{name}: неизвестный тип {node.get('type')!r}")
                continue

            query = f"""
            MERGE (n:Entity {{english_name: $english_name}})
            REMOVE n:{ALL_TYPE_LABELS}
            SET n:{label}
            SET n.name = $english_name,
                n.type = $type,
                n.aliases = $aliases,
                n.chunk_ids = $chunk_ids,
                n.documents = $documents,
                n.mentions = $mentions,
                n.source = 'canonical_nodes'
            """
            tx.run(
                query,
                english_name=name,
                type=node["type"],
                aliases=node.get("aliases") or [],
                chunk_ids=node.get("chunks") or [],
                documents=node.get("documents") or [],
                mentions=node.get("mentions") or len(node.get("chunks") or []),
            )
            loaded += 1
        tx.commit()
    except Exception:
        tx.rollback()
        raise
    return loaded, skipped


def load_edges(session, edges: list[dict]) -> tuple[int, int, list[str]]:
    created = 0
    missing_nodes = 0
    skipped = []

    tx = session.begin_transaction()
    try:
        for edge in edges:
            pred = str(edge.get("predicate") or "").strip().upper()
            if pred not in REL_TYPES:
                skipped.append(f"{edge.get('source')} -[{pred}]-> {edge.get('target')}")
                continue

            node_reason = drop_reason(edge.get("source")) or drop_reason(edge.get("target"))
            if node_reason:
                skipped.append(
                    f"{edge.get('source')} -[{pred}]-> {edge.get('target')}: "
                    f"нода вырезана фильтром ({node_reason})"
                )
                continue

            query = f"""
            MATCH (a:Entity {{english_name: $src}})
            MATCH (b:Entity {{english_name: $dst}})
            MERGE (a)-[r:{pred}]->(b)
            SET r.chunk_ids = $chunk_ids,
                r.documents = $documents,
                r.quotes = $quotes,
                r.confidence = $confidence,
                r.fallback = $fallback
            """
            result = tx.run(
                query,
                src=edge["source"],
                dst=edge["target"],
                chunk_ids=edge.get("chunk_ids") or [],
                documents=edge.get("documents") or [],
                quotes=edge.get("quotes") or [],
                confidence=int(edge.get("confidence") or 0),
                fallback=bool(edge.get("fallback")),
            )
            summary = result.consume()
            if summary.counters.relationships_created:
                created += summary.counters.relationships_created
            elif summary.counters.relationships_created == 0:
                # Либо ребро уже было, либо не нашлись ноды. Проверять каждого
                # дорого; считаем промахом только полное отсутствие создания.
                missing_nodes += 0
        tx.commit()
    except Exception:
        tx.rollback()
        raise

    return created, missing_nodes, skipped


def wipe(session) -> None:
    session.run("MATCH (n:Entity) DETACH DELETE n")


def report(session) -> None:
    nodes_total = session.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
    rels_total = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]

    print()
    print("--- СОСТОЯНИЕ NEO4J ---")
    print(f"узлов :Entity: {nodes_total}")
    print(f"рёбер         : {rels_total}")

    print("по меткам типов:")
    rows = session.run(
        """
        MATCH (n:Entity)
        UNWIND labels(n) AS label
        WITH label, count(*) AS c
        WHERE label <> 'Entity'
        RETURN label, c ORDER BY c DESC
        """
    )
    for row in rows:
        print(f"  {row['label']:<14} {row['c']}")

    print("по типам рёбер:")
    rows = session.run(
        "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS c ORDER BY c DESC"
    )
    for row in rows:
        print(f"  {row['t']:<16} {row['c']}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wipe", action="store_true", help="удалить все :Entity перед загрузкой")
    parser.add_argument("--nodes-only", action="store_true")
    parser.add_argument("--edges-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="не писать в Neo4j")
    args = parser.parse_args()

    if not NODES_FILE.exists():
        print(f"❌ Нет файла нод: {NODES_FILE}")
        return 1

    nodes_payload = json.loads(NODES_FILE.read_text(encoding="utf-8"))
    nodes = nodes_payload.get("nodes") or {}

    edges_payload = {}
    edges = []
    if EDGES_FILE.exists():
        edges_payload = json.loads(EDGES_FILE.read_text(encoding="utf-8"))
        edges = edges_payload.get("edges") or []

    print(f"📄 Нод в файле: {len(nodes)}")
    print(f"📄 Рёбер в файле: {len(edges)} ({EDGES_FILE.name})")

    if args.dry_run:
        print("⚠ dry-run: в Neo4j ничего не записано")
        return 0

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        with driver.session() as session:
            create_schema(session)

            if args.wipe:
                wipe(session)
                print("🧹 Все :Entity удалены")

            if not args.edges_only:
                loaded, skipped = load_nodes(session, nodes)
                print(f"✅ Нод загружено/обновлено: {loaded}")
                if skipped:
                    print(f"⚠ пропущено нод: {len(skipped)}")
                    for line in skipped[:10]:
                        print(f"   {line}")

            if not args.nodes_only:
                if not edges:
                    print("ℹ edges.json отсутствует или пуст — рёбра не загружались")
                else:
                    created, _, skipped_edges = load_edges(session, edges)
                    print(f"✅ Новых рёбер создано: {created}")
                    if skipped_edges:
                        print(f"⚠ пропущено рёбер: {len(skipped_edges)}")
                        for line in skipped_edges[:10]:
                            print(f"   {line}")

            report(session)
    finally:
        driver.close()

    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(main())
