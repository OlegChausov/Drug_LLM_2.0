# Data_making/analyze_nodes.py
"""
Количественный разбор кеша извлечения нод (Data_making/node_cache).

Зачем: глазами 400+ строк таблицы не видно системных проблем. Скрипт считает:
  - реальные дубли после простой нормализации (число/падеж, аббревиатуры,
    приставки тяжести);
  - имена с дженерик-словами (medicine, agent, substance, therapy, test…);
  - конфликты типов у одной ноды;
  - ноды, встретившиеся только в одном чанке (шум/хвост);
  - полные списки brand / enzyme / measurement;

Ничего не вызывает API и не пишет файлы — только читает кеш и печатает отчёт.

Запуск:
  .venv\\Scripts\\python.exe Data_making/analyze_nodes.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_extract_nodes import CACHE_DIR, load_chunks, merge_entity, pick_type  # noqa: E402

# Слова, которые не должны быть частью имени ноды (кроме устоявшихся классов,
# поэтому это не запрет, а сигнал для ручного просмотра).
GENERIC_TOKENS = {
    "medicine", "medicines", "medicinal", "agent", "agents",
    "substance", "substances", "therapy", "therapies",
    "treatment", "treatments", "product", "products",
    "effect", "effects", "test", "tests", "function", "functions",
    "level", "levels", "dose", "doses", "patient", "patients",
}

SEVERITY_PREFIXES = ("mild ", "moderate ", "severe ", "acute ", "chronic ")

# Аббревиатуры и клинические синонимы → каноническая форма.
CANON = {
    "ssri": "selective serotonin reuptake inhibitors",
    "ssris": "selective serotonin reuptake inhibitors",
    "snri": "serotonin and norepinephrine reuptake inhibitors",
    "snris": "serotonin and norepinephrine reuptake inhibitors",
    "maoi": "monoamine oxidase inhibitor",
    "maois": "monoamine oxidase inhibitor",
    "tca": "tricyclic antidepressant",
    "tcas": "tricyclic antidepressant",
    "nsaid": "nonsteroidal anti-inflammatory drug",
    "nsaids": "nonsteroidal anti-inflammatory drug",
    "adhd": "attention deficit hyperactivity disorder",
    "low blood sodium": "hyponatremia",
    "reduced blood pressure": "hypotension",
    "high blood pressure": "hypertension",
    "blood clotting time": "coagulation time",
    "blood glucose levels": "blood glucose",
}

# Неполная, но полезная нормализация словоформ: только то, что безопасно
# применять к англоязычным медицинским терминам.
def singular(name: str) -> str:
    if name.endswith("ies") and len(name) > 4:
        return name[:-3] + "y"
    if name.endswith(("ses", "xes", "ches", "shes", "zes")):
        return name[:-2]
    if name.endswith("s") and not name.endswith(("ss", "us", "is")):
        return name[:-1]
    return name


def canon_key(name: str) -> str:
    key = name
    for prefix in SEVERITY_PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    key = CANON.get(key, key)
    return singular(key)


def load_cache() -> tuple[dict, int, int, set[int]]:
    chunks = {c["id"]: c for c in load_chunks()}
    nodes: dict[str, dict] = {}
    mentions = 0
    rejected = 0
    used_chunks: set[int] = set()

    files = sorted(
        CACHE_DIR.glob("*.json"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else 0,
    )
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        chunk_id = int(data.get("chunk_id", path.stem))
        chunk = chunks.get(chunk_id)
        if chunk is None:
            continue
        used_chunks.add(chunk_id)
        rejected += int(data.get("rejected") or 0)
        for ent in data.get("entities") or []:
            merge_entity(nodes, ent, chunk)
            mentions += 1

    return nodes, mentions, rejected, used_chunks


def main() -> int:
    if not CACHE_DIR.exists():
        print(f"❌ Нет кеша: {CACHE_DIR}")
        return 1

    nodes, mentions, rejected, used_chunks = load_cache()
    if not nodes:
        print("❌ Кеш пуст")
        return 1

    by_type = Counter(pick_type(n["types"]) for n in nodes.values())

    print("=" * 100)
    print("РАЗБОР ИЗВЛЕЧЁННЫХ НОД")
    print("=" * 100)
    print(f"чанков в кеше:        {len(used_chunks)}")
    print(f"упоминаний:           {mentions}")
    print(f"уникальных нод:       {len(nodes)}")
    print(f"отброшено валидацией: {rejected}")
    print()
    print("по типам:")
    for typ, count in by_type.most_common():
        print(f"  {typ:<12} {count}")

    # --- дубли после нормализации ---
    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for name, node in nodes.items():
        groups[canon_key(name)].append((name, len(node["chunks"])))
    dups = {k: v for k, v in groups.items() if len(v) > 1}
    extra = sum(len(v) - 1 for v in dups.values())

    print()
    print(f"--- ДУБЛИ ПОСЛЕ НОРМАЛИЗАЦИИ: групп {len(dups)}, лишних нод {extra} ---")
    for key, items in sorted(dups.items(), key=lambda kv: -sum(c for _, c in kv[1]))[:40]:
        variants = ", ".join(f"{n} ({c})" for n, c in sorted(items, key=lambda x: -x[1]))
        print(f"  {key}: {variants}")

    # --- дженерик-слова ---
    generic = []
    for name, node in nodes.items():
        tokens = set(re.findall(r"[a-z]+", name))
        hit = tokens & GENERIC_TOKENS
        if hit:
            generic.append((name, pick_type(node["types"]), sorted(hit), len(node["chunks"])))
    generic.sort(key=lambda x: -x[3])
    print()
    print(f"--- ИМЕНА С ДЖЕНЕРИК-СЛОВАМИ: {len(generic)} ---")
    for name, typ, hit, count in generic[:60]:
        print(f"  {name:<42} {typ:<12} chunks={count} слова={hit}")

    # --- приставки тяжести ---
    severity = [
        (name, pick_type(node["types"]), len(node["chunks"]))
        for name, node in nodes.items()
        if name.startswith(SEVERITY_PREFIXES)
    ]
    severity.sort(key=lambda x: -x[2])
    print()
    print(f"--- ИМЕНА С ПРИСТАВКОЙ ТЯЖЕСТИ: {len(severity)} ---")
    for name, typ, count in severity[:40]:
        print(f"  {name:<42} {typ:<12} chunks={count}")

    # --- конфликты типов ---
    conflicts = [
        (name, dict(node["types"]), len(node["chunks"]))
        for name, node in nodes.items()
        if len(node["types"]) > 1
    ]
    conflicts.sort(key=lambda x: -x[2])
    print()
    print(f"--- КОНФЛИКТЫ ТИПОВ У ОДНОЙ НОДЫ: {len(conflicts)} ---")
    for name, types, count in conflicts[:40]:
        print(f"  {name:<42} {types} chunks={count}")

    # --- одноразовые ноды ---
    single = [n for n, node in nodes.items() if len(node["chunks"]) == 1]
    print()
    print(f"--- НОДЫ В ОДНОМ ЧАНКЕ: {len(single)} из {len(nodes)} "
          f"({100 * len(single) / len(nodes):.0f}%) ---")

    # --- полные списки специальных типов ---
    for special in ("brand", "enzyme", "measurement"):
        items = sorted(
            (n, len(node["chunks"]), sorted(node["documents"]))
            for n, node in nodes.items()
            if pick_type(node["types"]) == special
        )
        print()
        print(f"--- TYPE={special}: {len(items)} ---")
        for name, count, docs in items:
            print(f"  {name:<42} chunks={count} docs={docs}")

    # --- покрытие документов ---
    print()
    print("--- ПОКРЫТИЕ ДОКУМЕНТОВ ---")
    doc_nodes: dict[str, set[str]] = defaultdict(set)
    for name, node in nodes.items():
        for doc in node["documents"]:
            doc_nodes[doc].add(name)
    for doc, names in sorted(doc_nodes.items(), key=lambda kv: -len(kv[1])):
        print(f"  {doc:<14} нод={len(names)}")

    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(main())
