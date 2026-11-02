"""
ШАГ 1 ПАЙПЛАЙНА — нарезка исходных текстов на чанки.

Вход : raw_and_json_data/real_data.json   (документы: document, section, text)
Выход: raw_and_json_data/new_real_data.json  (плоский список чанков с id)

Правила нарезки: режем по ". ", граница — от 1400 до 1500 символов,
хвост короче 500 символов не отрезаем, начало чанка — с заглавной буквы.
Полученные id чанков дальше используются в chunks_export_enriched.json,
в chunk_ids у рёбер графа и как id точек в Qdrant.

Запуск: python Data_making/chunk_maker.py
"""

import ijson
import json
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "raw_and_json_data")

INPUT = os.path.join(DATA_DIR, "real_data.json")
OUTPUT = os.path.join(DATA_DIR, "new_real_data.json")

MAX_LEN = 1500
CUT_SEARCH_START = 1400
MIN_TAIL = 500


def split_text(text: str):
    """
    Разбивает text на чанки по правилам:
    - добавляем пробел в конец
    - ищем точку + пробел после 1400 символов
    - конец чанка только ". "
    - начало чанка только заглавная буква
    - хвост <500 символов — не резать
    """

    text = text.strip() + " "
    chunks = []
    start = 0
    n = len(text)

    while start < n:
        # если оставшийся текст маленький — забираем целиком
        if n - start <= MAX_LEN:
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break

        # ищем точку после CUT_SEARCH_START
        search_from = start + CUT_SEARCH_START
        if search_from >= n:
            search_from = start

        cut_pos = text.find(". ", search_from)

        # если точка не найдена — режем по MAX_LEN
        if cut_pos == -1:
            cut_pos = start + MAX_LEN

        # проверяем хвост
        tail_len = n - (cut_pos + 2)
        if tail_len < MIN_TAIL:
            # хвост слишком маленький — забираем всё целиком
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break

        # формируем чанк
        chunk = text[start:cut_pos + 2].strip()

        # начало чанка должно быть с заглавной буквы
        if not chunk or not chunk[0].isupper():
            # если не заглавная — расширяем до следующей точки
            next_cut = text.find(". ", cut_pos + 2)
            if next_cut == -1:
                next_cut = n
            chunk = text[start:next_cut + 2].strip()
            cut_pos = next_cut

        chunks.append(chunk)

        # двигаем указатель
        start = cut_pos + 2

    return chunks


def process():
    new_items = []
    new_id_counter = 1

    with open(INPUT, "r", encoding="utf-8") as f:
        items = ijson.items(f, "item")

        for item in items:
            document = item["document"]
            section = item["section"]
            text = item["text"]

            chunks = split_text(text)

            for ch in chunks:
                new_items.append({
                    "id": new_id_counter,
                    "document": document,
                    "section": section,
                    "text": ch
                })
                new_id_counter += 1

    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(new_items, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    process()
