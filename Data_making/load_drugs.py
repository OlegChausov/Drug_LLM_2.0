"""
ШАГ 6a ПАЙПЛАЙНА — заливка чанков в Qdrant (векторная база).

Вход : raw_and_json_data/new_real_data.json (id, document, section, text)
Выход: коллекция "drugs" в Qdrant (1024-мерный e5-эмбеддинг, косинус)

ВАЖНО: скрипт УДАЛЯЕТ коллекцию "drugs" и создаёт её заново при каждом
запуске. id точки = id чанка, поэтому chunk_ids из рёбер графа напрямую
превращаются в тексты чанков (см. LLM_app/langgraph/rag.py: get_chunks_by_ids).

Запуск: python Data_making/load_drugs.py
"""

import ijson
import os
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, PayloadSchemaType, VectorParams
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "raw_and_json_data", "new_real_data.json")
COLLECTION = "drugs"

client = QdrantClient(os.getenv("QDRANT_URL", "http://localhost:6333"), timeout=120.0)
model = SentenceTransformer(os.getenv("EMBED_MODEL_NAME", "intfloat/multilingual-e5-large"))

# --- ОПАСНО: полная перезаливка коллекции ---
client.delete_collection(COLLECTION)

client.create_collection(
    collection_name=COLLECTION,
    vectors_config=VectorParams(size=1024, distance="Cosine")
)




BATCH_SIZE = 50
batch = []


with open(DATA_FILE, "r", encoding="utf-8") as f:
    items = ijson.items(f, "item")

    for item in items:
        text = item["text"]
        embedding = model.encode(text).tolist()
        id = int(item["id"])

        batch.append(
            PointStruct(
                id=id,
                vector=embedding,
                payload={
                    "document": item["document"],
                    "section": item["section"],
                    "text": text
                }
            )
        )

        if len(batch) == BATCH_SIZE:
            client.upsert(collection_name=COLLECTION, points=batch)
            print(f"Загружено {len(batch)}")
            batch = []

if batch:
    client.upsert(collection_name=COLLECTION, points=batch)
    print(f"Загружено финальные {len(batch)}")

# Индекс по document
client.create_payload_index(
    collection_name=COLLECTION,
    field_name="document",
    field_schema=PayloadSchemaType.KEYWORD,
)

# Индекс по section
client.create_payload_index(
    collection_name=COLLECTION,
    field_name="section",
    field_schema=PayloadSchemaType.KEYWORD,
)

print("Готово!")