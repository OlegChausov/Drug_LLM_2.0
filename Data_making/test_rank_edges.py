# _tmp_rank_check.py — быстрый стенд для rank_edges без Neo4j/Qdrant.
# Проверяет, что бюджет глубины делится между типами связи и не сгорает.

from LLM_app.langgraph.rag import rank_edges, DEPTH_QUOTA, MAX_GRAPH_EDGES


def edge(src, rel, dst, depth=1, evidence=1):
    return {
        "source": src,
        "relation": rel,
        "target": dst,
        "depth": depth,
        "evidence": evidence,
    }


def stats(edges):
    out = {}
    for e in edges:
        out[e["relation"]] = out.get(e["relation"], 0) + 1
    return out


print("DEPTH_QUOTA:", DEPTH_QUOTA, "MAX_GRAPH_EDGES:", MAX_GRAPH_EDGES)

# --- 1. Общий вопрос: один узел, все четыре типа (как "расскажи про сертралин")
edges = []
edges += [edge("sertraline", "INTERACTS_WITH", f"partner{i}", 1, 5 - i) for i in range(20)]
edges += [edge("sertraline", "TREATS", f"condition{i}", 1, 4) for i in range(3)]
edges += [edge("sertraline", "CAUSES", f"effect{i}", 1, 10 - i) for i in range(100)]
r = rank_edges(edges, {"sertraline"}, MAX_GRAPH_EDGES)
print("\n1) mixed types, keep=%s -> %s" % (len(r), stats(r)))
assert r, "пустой результат"
assert stats(r).get("CAUSES", 0) >= 1, "побочки снова вытеснены!"
assert stats(r).get("TREATS", 0) >= 1, "показания вытеснены!"
# все рёбра здесь имеют depth=1, поэтому потолок — квота глубины 1, а не keep
assert len(r) == DEPTH_QUOTA[1], "бюджет глубины не израсходован: %s" % len(r)

# --- 2. Целевой вопрос "какие побочки" (один тип) — весь бюджет на CAUSES
r = rank_edges([e for e in edges if e["relation"] == "CAUSES"], {"sertraline"}, MAX_GRAPH_EDGES)
print("2) only CAUSES -> %s (было 6)" % stats(r))
assert len(r) == DEPTH_QUOTA[1], "квота глубины 1 не отдана целиком одному типу: %s" % len(r)

# --- 3. Прямая пара из вопроса имеет приоритет
pair = edge("sertraline", "TREATS", "obsessive-compulsive disorder", 1, 1)
r = rank_edges([pair] + edges, {"sertraline", "obsessive-compulsive disorder"}, 5)
print("3) pair first ->", [(e["source"], e["relation"], e["target"]) for e in r[:2]])
assert r[0] is pair, "прямая пара не первая"

# --- 4. Малый бюджет: по одному ребру на тип, а не всё одному
r = rank_edges(edges, {"sertraline"}, 3)
print("4) keep=3 -> %s types=%s" % (len(r), stats(r)))
assert len({e["relation"] for e in r}) == 3, "типы не сбалансированы: %s" % stats(r)

# --- 5. Тип без рёбер не «съедает» бюджет: недобор отдаётся другим
edges2 = [edge("sertraline", "INTERACTS_WITH", f"p{i}", 1, 3) for i in range(4)]
edges2 += [edge("sertraline", "CAUSES", f"e{i}", 1, 2) for i in range(50)]
r = rank_edges(edges2, {"sertraline"}, MAX_GRAPH_EDGES)
print("5) 4 INTERACTS + 50 CAUSES -> %s" % stats(r))
# все рёбра depth=1, значит потолок — квота глубины 1
assert len(r) == DEPTH_QUOTA[1], "слоты сгорели: %s из %s" % (len(r), DEPTH_QUOTA[1])
assert stats(r)["CAUSES"] > DEPTH_QUOTA[1] // 2, "недобор INTERACTS не перераспределён"

# --- 6. keep=0 → пусто
assert rank_edges(edges, {"sertraline"}, 0) == []
print("6) keep=0 -> []")

# --- 7. Квота по глубинам: depth2/depth3 не вытесняют depth1
deep = [edge("x", "TREATS", f"y{i}", 2, 99) for i in range(50)]
r = rank_edges(edges + deep, {"sertraline"}, 100)
per_depth = {d: len([e for e in r if e["depth"] == d]) for d in (1, 2, 3)}
print("7) depths ->", per_depth)
assert per_depth[1] == DEPTH_QUOTA[1], "квота глубины 1 нарушена: %s" % per_depth[1]
assert per_depth[2] == DEPTH_QUOTA[2], "квота глубины 2 нарушена: %s" % per_depth[2]
assert per_depth[3] == 0, "на глубине 3 нет рёбер, а слоты заняты"

print("\nOK: все проверки прошли")
