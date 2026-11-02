"""
ШАГ 2 ПАЙПЛАЙНА (обратный) — выгрузка узлов из Neo4j в JSON.

Вход : работающая база Neo4j, узлы :NER (name, type, english_name, chunks)
Выход: canonical_entities.json — словарь {русское_имя: {type, english_name, chunks}}

Зачем: пересобрать/сохранить справочник сущностей из уже загруженного графа,
чтобы затем гонять по нему extract_relations.py без повторного NER.

Запуск: python Data_making/extract_nodes.py
"""

import json
import os
from neo4j import GraphDatabase

# ===========================================================================
# НАСТРОЙКИ
# ===========================================================================
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j_for_drugs")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(BASE_DIR, "canonical_entities.json")
NAME_PROPERTY = "name"


# ===========================================================================
# ПОДКЛЮЧЕНИЕ
# ===========================================================================
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

try:
    with driver.session(database=NEO4J_DATABASE) as session:
        session.run("RETURN 1").single()
    print(f"✅ Neo4j подключён")
except Exception as e:
    print(f"❌ Ошибка подключения: {e}")
    driver.close()
    raise


# ===========================================================================
# ЭКСПОРТ
# ===========================================================================
exported = {}
stats = {}
no_english = []

with driver.session(database=NEO4J_DATABASE) as session:
    result = session.run(f"""
        MATCH (n)
        RETURN labels(n)[0] AS label,
               n.{NAME_PROPERTY} AS name,
               n.english_name AS english_name,
               n.chunks AS chunks
        ORDER BY name
    """)

    for r in result:
        name = r["name"]
        label = r["label"]
        en = r["english_name"]
        chunks = r["chunks"] or []

        # Приводим chunks к чистому виду: int, без дублей, отсортированные
        chunks = sorted({int(c) for c in chunks if c is not None})

        exported[name] = {
            "type": label,
            "english_name": en,          # ← добавили
            "chunks": chunks,
        }

        stats[label] = stats.get(label, 0) + 1

        if en is None:
            no_english.append((label, name))

driver.close()


# ===========================================================================
# СОХРАНЕНИЕ
# ===========================================================================
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(exported, f, ensure_ascii=False, indent=2)


# ===========================================================================
# ОТЧЁТ
# ===========================================================================
print(f"\n✅ Экспортировано узлов: {len(exported)}")
print(f"📁 Файл: {OUTPUT_FILE}")

print(f"\n📊 По лейблам:")
for label, cnt in sorted(stats.items(), key=lambda x: -x[1]):
    print(f"   {label:18s}: {cnt}")

# Сколько с english_name, сколько без
with_en = sum(1 for v in exported.values() if v["english_name"])
without_en = len(exported) - with_en
print(f"\n📊 english_name:")
print(f"   С переводом:  {with_en}")
print(f"   Без перевода: {without_en}")

if no_english:
    print(f"\n⚠️  Узлы без english_name:")
    for label, name in no_english[:20]:
        print(f"   [{label:18s}] {name}")
    if len(no_english) > 20:
        print(f"   ... и ещё {len(no_english) - 20}")

# Примеры
print(f"\n🔍 Примеры из файла:")
for i, (name, data) in enumerate(list(exported.items())[:3]):
    print(f"   \"{name}\":")
    print(f"      type:         {data['type']}")
    print(f"      english_name: {data['english_name']}")
    print(f"      chunks:       {data['chunks'][:8]}{'...' if len(data['chunks']) > 8 else ''}")

print(f"\n✅ Готово.")