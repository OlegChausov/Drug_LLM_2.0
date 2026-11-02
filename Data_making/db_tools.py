"""
ОБСЛУЖИВАНИЕ ГРАФА (не шаг пайплайна) — проверка и очистка Neo4j.

    python Data_making/db_tools.py --check              # что сейчас в базе
    python Data_making/db_tools.py --wipe-relations     # удалить все рёбра RELATION
    python Data_making/db_tools.py --wipe-relations --check

Параметры подключения берутся из .env в корне проекта (или дефолты).
"""
import argparse
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT_DIR, ".env"))
except ImportError:
    pass

from neo4j import GraphDatabase  # noqa: E402

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
USER = os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j_for_drugs")
DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


def check(session):
    print("=" * 66)
    print("СОСТОЯНИЕ БАЗЫ")
    print("=" * 66)

    total = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    ner = session.run("MATCH (n:NER) RETURN count(n) AS c").single()["c"]
    print(f"  узлов всего    : {total}")
    print(f"  узлов :NER     : {ner}")

    labels = session.run(
        "MATCH (n) UNWIND labels(n) AS l RETURN l AS label, count(*) AS c ORDER BY c DESC"
    )
    print("  лейблы: " + ", ".join(f"{r['label']}={r['c']}" for r in labels))

    rtypes = session.run(
        "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS c ORDER BY c DESC"
    )
    rows = list(rtypes)
    if rows:
        print("  типы рёбер: " + ", ".join(f"{r['t']}={r['c']}" for r in rows))
    else:
        print("  типы рёбер: (рёбер нет)")

    rels = session.run("MATCH ()-[r:RELATION]->() RETURN count(r) AS c").single()["c"]
    print(f"  рёбер RELATION : {rels}")

    if rels:
        print("\n  по свойству r.type:")
        for rec in session.run(
            "MATCH ()-[r:RELATION]->() "
            "RETURN coalesce(r.type, '<нет свойства>') AS t, count(*) AS c "
            "ORDER BY c DESC"
        ):
            print(f"     {rec['t']:20s} {rec['c']}")

        has_english = session.run(
            "MATCH (n:NER) WHERE n.english_name IS NOT NULL RETURN count(n) AS c"
        ).single()["c"]
        print(f"\n  узлов с english_name: {has_english} из {ner}")

        print("\n  топ-5 узлов по степени:")
        for rec in session.run(
            "MATCH (n:NER)-[r]-() RETURN n.name AS name, count(r) AS c "
            "ORDER BY c DESC LIMIT 5"
        ):
            print(f"     {rec['c']:4d}  {rec['name']}")

        print("\n  пример ребра:")
        for rec in session.run(
            "MATCH (a:NER)-[r:RELATION]->(b:NER) "
            "RETURN a.name AS a, coalesce(r.type,'?') AS t, b.name AS b, "
            "coalesce(r.chunk_ids, []) AS ch LIMIT 3"
        ):
            print(f"     {rec['a']} -[{rec['t']}]-> {rec['b']}  chunks={rec['ch']}")
    print()


def wipe_relations(session, batch_size=5000):
    print("=" * 66)
    print("УДАЛЕНИЕ СТАРЫХ РЁБЕР RELATION")
    print("=" * 66)
    before = session.run("MATCH ()-[r:RELATION]->() RETURN count(r) AS c").single()["c"]
    print(f"  было рёбер: {before}")

    other = list(session.run(
        "MATCH ()-[r]->() WHERE NOT type(r) = 'RELATION' "
        "RETURN type(r) AS t, count(*) AS c"
    ))
    if other:
        print("  ⚠️ есть рёбра других типов (не тронуты): "
              + ", ".join(f"{r['t']}={r['c']}" for r in other))

    total_deleted = 0
    while True:
        rec = session.run(
            "MATCH ()-[r:RELATION]->() WITH r LIMIT $lim DELETE r RETURN count(*) AS c",
            lim=batch_size,
        ).single()
        deleted = rec["c"] if rec else 0
        total_deleted += deleted
        print(f"  удалено пачкой: {deleted} (всего {total_deleted})")
        if deleted == 0:
            break

    after = session.run("MATCH ()-[r:RELATION]->() RETURN count(r) AS c").single()["c"]
    print(f"  ✅ удалено {total_deleted}, осталось RELATION: {after}\n")
    return total_deleted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--wipe-relations", action="store_true")
    args = ap.parse_args()

    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    try:
        with driver.session(database=DATABASE) as session:
            session.run("RETURN 1")
            print(f"✅ подключено: {URI} / {DATABASE}\n")
            if args.wipe_relations:
                wipe_relations(session)
            if args.check or not args.wipe_relations:
                check(session)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
