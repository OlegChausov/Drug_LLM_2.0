"""
ШАГ 6b ПАЙПЛАЙНА — загрузка узлов и связей в Neo4j.

Перед повторной заливкой старые рёбра надо убрать:
    python Data_making/db_tools.py --wipe-relations

Загрузка графа связей в Neo4j.

Что делает:
  1. Создаёт узлы из canonical_entities.json (с type, english_name).
  2. Создаёт связи из relations_clean.json (с relation_type, chunk_ids).
  3. Показывает статистику.

Запуск:
    pip install neo4j
    python load_to_neo4j.py
"""

import json
import os
import sys
from neo4j import GraphDatabase

# Windows-консоль: чтобы «✅/⚠️» в логах не роняли скрипт
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), ".env"))
except ImportError:
    pass


# ===========================================================================
# НАСТРОЙКИ (из .env, с дефолтами)
# ===========================================================================
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j_for_drugs")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

ENTITIES_FILE = os.path.join(BASE_DIR, "canonical_entities.json")
RELATIONS_FILE = os.path.join(OUTPUT_DIR, "relations_clean.json")


# ===========================================================================
# ЗАГРУЗКА JSON
# ===========================================================================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


print("Загрузка данных...")
entities = load_json(ENTITIES_FILE)
relations = load_json(RELATIONS_FILE)
print(f"  Сущностей: {len(entities)}")
print(f"  Связей:    {len(relations)}")


# ===========================================================================
# ПОДКЛЮЧЕНИЕ
# ===========================================================================
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

try:
    with driver.session(database=NEO4J_DATABASE) as session:
        session.run("RETURN 1")
    print("✅ Neo4j подключён.")
except Exception as e:
    print(f"❌ Ошибка подключения: {e}")
    driver.close()
    exit(1)


# ===========================================================================
# ЗАГРУЗКА
# ===========================================================================
with driver.session(database=NEO4J_DATABASE) as session:
    # --- Индексы для скорости ---
    print("\n1. Создание индексов...")
    session.run("CREATE INDEX ner_name IF NOT EXISTS FOR (n:NER) ON (n.name)")
    session.run("CREATE INDEX drug_name IF NOT EXISTS FOR (n:Drug) ON (n.name)")
    session.run("CREATE INDEX disease_name IF NOT EXISTS FOR (n:Disease) ON (n.name)")
    session.run("CREATE INDEX side_effect_name IF NOT EXISTS FOR (n:SideEffect) ON (n.name)")
    print("   ✅ Готово.")

    # --- Узлы ---
    print("\n2. Загрузка узлов...")
    nodes_batch = []
    for name, data in entities.items():
        nodes_batch.append({
            "name": name,
            "type": data.get("type", "Unknown"),
            "english_name": data.get("english_name", name),
            "chunks": data.get("chunks", []),
        })

    # Узлы загружаем пачками по 500
    for i in range(0, len(nodes_batch), 500):
        batch = nodes_batch[i:i + 500]
        session.run("""
            UNWIND $batch AS row
            MERGE (n:NER {name: row.name})
            SET n.type = row.type,
                n.english_name = row.english_name,
                n.chunks = row.chunks
        """, batch=batch)
    print(f"   ✅ Загружено {len(nodes_batch)} узлов.")

    # --- Динамические лейблы по типу ---
    print("\n3. Назначение лейблов по типу...")
    for type_name in ["Drug", "ActiveIngredient", "Disease", "Symptom",
                      "SideEffect", "Organ"]:
        session.run(f"""
            MATCH (n:NER {{type: "{type_name}"}})
            SET n:{type_name}
        """)
    print("   ✅ Готово.")

    # --- Связи ---
    print("\n4. Загрузка связей...")
    rels_batch = []
    for r in relations:
        rels_batch.append({
            "source": r["source"],
            "target": r["target"],
            "relation": r["relation"],
            "chunk_ids": r.get("chunk_ids", []),
        })

    for i in range(0, len(rels_batch), 500):
        batch = rels_batch[i:i + 500]
        session.run("""
            UNWIND $batch AS row
            MATCH (a:NER {name: row.source})
            MATCH (b:NER {name: row.target})
            MERGE (a)-[r:RELATION {type: row.relation}]->(b)
            SET r.chunk_ids = row.chunk_ids
        """, batch=batch)
    print(f"   ✅ Загружено {len(rels_batch)} связей.")


# ===========================================================================
# СТАТИСТИКА
# ===========================================================================
print("\n" + "=" * 60)
print("СТАТИСТИКА")
print("=" * 60)

with driver.session(database=NEO4J_DATABASE) as session:
    # Всего узлов и связей
    nodes_count = session.run("MATCH (n:NER) RETURN count(n) AS c").single()["c"]
    rels_count = session.run("MATCH ()-[r:RELATION]->() RETURN count(r) AS c").single()["c"]
    print(f"   Узлов:  {nodes_count}")
    print(f"   Связей: {rels_count}")

    # Распределение по типам связей
    print("\n   Связи по типам:")
    for rec in session.run("""
        MATCH ()-[r:RELATION]->()
        RETURN r.type AS type, count(r) AS cnt
        ORDER BY cnt DESC
    """):
        print(f"      {rec['type']:20s}: {rec['cnt']}")

    # Распределение по типам узлов
    print("\n   Узлы по типам:")
    for rec in session.run("""
        MATCH (n:NER)
        RETURN n.type AS type, count(n) AS cnt
        ORDER BY cnt DESC
    """):
        print(f"      {rec['type']:20s}: {rec['cnt']}")


driver.close()
print("\n✅ Готово. Граф загружен в Neo4j.")
print("\nОткрой Neo4j Browser: http://localhost:7474")
print("Проверь: MATCH (n:NER) RETURN n LIMIT 25")