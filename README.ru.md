# Drug LLM 2.0 — RAG-помощник по антидепрессантам

[English](README.md) | **Русский**

Локальный LLM-чат для вопросов об антидепрессантах. Ответы строятся не по
«памяти» модели, а по **найденным источникам**: фрагментам инструкций из
**Qdrant** и типизированному графу связей «препарат — вещество — эффект» в
**Neo4j**. Если найденного контекста не хватает, ассистент либо честно
говорит об этом, либо уходит в веб-поиск и показывает источники.

Модель работает локально через **Ollama**. Подойдёт любая модель, которую
поддерживает Ollama; активная модель задаётся переменной `MODEL` в `.env`,
код менять не нужно. По умолчанию все роли пайплайна используют одну модель,
поэтому Ollama держит в памяти **одну** копию даже на CPU.

> ⚠️ **Это не замена врачу.** При тяжёлой депрессии или мыслях о суициде
> обращайтесь в экстренные службы. Ассистент специально направляет к
> специалисту и старается не выдавать неподтверждённые медицинские факты.

---

## Что нового в 2.0

- **LangGraph вместо цепочек LangChain.** Ход теперь — явная машина
  состояний (`#0–#10`) с объявленными узлами и переходами. `langchain-ollama`
  остаётся только клиентом Ollama; оркестрация — на LangGraph.
- **Веб-поиск Tavily.** Если черновик неполный, `#7` ищет в вебе, а `#9`
  собирает ответ по найденным страницам. Вопросы «где купить» уходят в
  поиск аптек.
- **LLM-as-judge (LLM eval).** `#5` использует модель как градера: сверяет
  черновик с теми же чанками, которые видел генератор, и выносит вердикт
  `ok`, `incomplete` или `hallucination`.
- **Динамические сценарии RAG.** Маршрут зависит от вопроса и вердикта:
  вектор + граф, только граф, веб-fallback или безопасный отказ. Одной
  фиксированной цепочки больше нет.

---

## Возможности

- **Гибридный RAG** — векторный поиск по чанкам инструкций и обход графа по
  типизированным связям (`TREATS`, `CAUSES`, `INTERACTS_WITH`, `CONTAINS`).
- **Ответы по источникам** — генерация идёт по найденным чанкам, а градер
  (`#5`) проверяет черновик на галлюцинации и неполноту.
- **Безопасный fallback** — если черновик неполный, ход уходит в веб-поиск
  (`#7`), затем в ответ по веб-источникам (`#9`). Если ничего не найдено,
  пользователь получает честное «ответа не нашлось», а не выдумку.
- **Вопросы о покупке** — «где купить» уходит в веб-ветку с запросом про
  аптеки; адреса проверяются по найденному веб-контексту.
- **Потоковый интерфейс** — готовый ответ отправляется в браузер кусками по
  словам, поэтому текст появляется постепенно даже на CPU.
- **Локально и приватно** — Ollama, Qdrant и Neo4j могут работать целиком на
  вашей машине; вопросы пользователя не уходят наружу.
- **Docker-запуск** — граф и векторная база автоматически скачиваются с
  Hugging Face при первом старте.

---

## Стек

| Слой | Технология | Роль |
|---|---|---|
| LLM | [Ollama](https://ollama.com) | локальный запуск модели |
| Оркестрация | [LangGraph](https://langchain-ai.github.io/langgraph/) | граф хода `#0–#10` |
| Клиент LLM | `langchain-ollama` | промпты, JSON-режим, стриминг |
| Векторный поиск | [Qdrant](https://qdrant.tech) | чанки инструкций и эмбеддинги |
| Граф знаний | [Neo4j](https://neo4j.com) | типизированные связи препаратов |
| Эмбеддинги | `intfloat/multilingual-e5-large` | общие для индексации и запросов |
| Backend | [FastAPI](https://fastapi.tiangolo.com) | HTTP/WebSocket, UI, стриминг |
| Frontend | Jinja2 + vanilla JS + `marked` | чат и встраиваемый виджет |

Python 3.12 · Docker Compose · по умолчанию рассчитано на CPU.

---

## Архитектура

Один ход — это машина состояний LangGraph:

```mermaid
flowchart TD
    A["#0 intake"] --> B["#1 extract"]
    B -->|есть сущности| C["#2 retrieve"]
    B -->|нет сущностей| D["#3 context"]
    C --> D
    D --> E["#4 generate"]
    E --> F["#5 grade"]
    F -->|ok| G["#10 stream"]
    F -->|hallucination| H["#6 фиксированный ответ"]
    H --> G
    F -->|incomplete| I["#7 web search"]
    I -->|ничего не найдено| J["#8 ответа нет"]
    J --> G
    I -->|есть веб-контекст| K["#9 generate web"]
    K --> G
```

- `#1` извлекает сущности и типы связей из вопроса.
- `#2` ищет чанки в Qdrant и расширяет их через Neo4j.
- `#3` сохраняет ход в контекст диалога и замораживает снимок.
- `#4` пишет черновик по найденным чанкам.
- `#5` оценивает черновик: `ok`, `hallucination` или `incomplete`.
- `#7` ищет в вебе, если черновик неполный.
- `#9` пишет финальный ответ по веб-контексту и черновику.
- `#10` отправляет готовый текст в браузер кусками.

Визуальная версия — в [`New circuit.drawio.xml`](New%20circuit.drawio.xml)
и [`assets/images/circuit.png`](assets/images/circuit.png). Текстовое
описание — в [`New circuit langgraph.md`](New%20circuit%20langgraph.md).

---

## Интерфейсы

| Интерфейс | URL | Назначение |
|---|---|---|
| Полноэкранный чат | `http://127.0.0.1:8000/ui_lg` | чат с памятью диалога |
| Виджет | `http://127.0.0.1:8000/widget` | компактная версия для встраивания |
| WebSocket | `ws://127.0.0.1:8000/ws_lg` | текстовый протокол обоих UI |

### Встраивание виджета

```html
<iframe src="http://YOUR_DOMAIN:8000/widget"
        style="position: fixed; right: 20px; bottom: 20px;
               width: 380px; height: 600px; border: none;
               border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.15);">
</iframe>
```

---

## Скриншоты

### Полноэкранный чат

![Чат: обзор препарата](assets/images/chat.png)
![Чат: депрессия и лечение](assets/images/chat2.png)
![Чат: где купить](assets/images/chat4.png)
![Чат: безопасность и отзывы](assets/images/chat5.png)
![Чат: веб-источники](assets/images/chat6.png)

### Встраиваемый виджет

![Виджет: сертралин](assets/images/chat1.png)
![Виджет: алкоголь](assets/images/chat3.png)

### Граф знаний

![Обзор графа](assets/images/graph.png)
![Граф: психиатрические термины](assets/images/graph1.png)
![Граф: кластер](assets/images/graph3.png)
![Граф: Neo4j Browser](assets/images/graph4.png)

### Векторный поиск

![Кластеры по препаратам](assets/images/vector.png)
![Кластеры по разделам](assets/images/vector1.png)

---

## Требования

- Docker Engine 24+ / Docker Desktop с Compose v2
- Ollama поднимается сервисом `ollama` в Docker Compose (устанавливать на хост не нужно)
- RAM: минимум 8 ГБ, рекомендуется 16 ГБ
- Диск: ~6 ГБ (базы ~0.8 ГБ + модели Ollama ~4 ГБ)
- Свободные порты: `8000`, `11434`, `6333`, `6334`, `7474`, `7687`

---

## Быстрый старт

### 1. Клонировать репозиторий

```bash
git clone https://github.com/OlegChausov/Drug_LLM_2.0.git
cd Drug_LLM_2.0
```

### 2. Создать `.env`

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Как минимум проверьте:

- `NEO4J_PASSWORD` — не короче 8 символов, только латиница, цифры и `_`
  (без `$`, кавычек и пробелов).
- `MODEL` — модель, которую вы скачаете в контейнер Ollama.
- `TAVILY_API_KEY` — опционально; без него веб-ветка отключена.
- `HF_TOKEN` — опционально для публичного датасета.

Файл должен быть в **UTF-8 без BOM** с переводами строк **LF**. Если сохранить
его в Notepad как CRLF, в пароль Neo4j может попасть `\r`.

### 3. Запустить стек

```bash
docker compose up -d
```

Поднимаются `storage-init` (разовая загрузка баз), `qdrant`, `neo4j` и
`ollama`. Первая загрузка баз — ~740 МБ; повторно она пропускается, пока
существует `storage/.ready`. Образ Ollama скачивается при первом старте.

Прогресс:

```bash
docker compose logs -f storage-init
```

### 4. Скачать модель в Ollama

Модель не входит в образ; скачайте её один раз в volume `ollama_models`:

```bash
docker compose exec ollama ollama pull qwen3:4b
docker compose exec ollama ollama list
```

Если вы изменили `MODEL` в `.env`, скачивайте это имя.

### 5. Запустить приложение на хосте

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn LLM_app.main:app --host 127.0.0.1 --port 8000
```

При первом запросе скачается модель эмбеддингов (~2 ГБ) в кэш Hugging Face.
Это ожидаемо.

### 6. Открыть

- Чат: <http://127.0.0.1:8000/ui_lg>
- Виджет: <http://127.0.0.1:8000/widget>

### Полный Docker-режим

Чтобы запустить в Docker ещё и FastAPI:

```bash
docker compose --profile full up -d --build
```

Контейнер приложения обращается к Ollama по имени сервиса
`http://ollama:11434` внутри сети Compose; `docker-compose.yml` задаёт это
автоматически. Модель скачивается той же командой из шага 4.

---

## Конфигурация

Основные переменные описаны в `.env.example`. Самые важные:

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | адрес Ollama; в полном Docker-режиме переопределяется на `http://ollama:11434` |
| `OLLAMA_PORT` | `11434` | порт контейнера Ollama на хосте |
| `OLLAMA_VERSION` | `latest` | тег образа Ollama |
| `MODEL` | `qwen3:4b` | модель для ответов, NER и градера |
| `MODEL_EXTRACT` / `MODEL_GRADER` | пусто → наследует `MODEL` | отдельные модели на роли; каждое новое имя — ещё одна копия в RAM |
| `LLM_NUM_CTX` | `4096` | общее окно контекста для всех ролей |
| `LLM_NUM_PREDICT` | `1500` | максимум токенов основного ответа |
| `EXTRACT_NUM_PREDICT` / `GRADER_NUM_PREDICT` | `300` / `200` | лимиты токенов для JSON-ролей |
| `LLM_THINK` | `1` | не показывать рассуждения думающих моделей в ответе |
| `OLLAMA_KEEP_ALIVE` | `30m` | сколько модель остаётся в RAM |
| `LLM_MAX_CONCURRENT` | `1` | сколько LLM-вызовов идёт одновременно |
| `LLM_REQUESTS_CONCURRENT` | `1` | сколько запросов обслуживается целиком одновременно |
| `QDRANT_URL` / `QDRANT_COLLECTION` | `http://127.0.0.1:6333` / `drugs` | векторная база |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | `bolt://127.0.0.1:7687` / `neo4j` / — | графовая база |
| `EMBED_MODEL_NAME` | `intfloat/multilingual-e5-large` | модель эмбеддингов |
| `TOP_K_CHUNKS` | `3` | сколько векторных фрагментов брать на вопрос |
| `MAX_GRAPH_EDGES` | `18` | потолок связей графа в промпте |
| `TAVILY_API_KEY` | пусто | веб-поиск для fallback-ветки |
| `HF_REPO_ID` | `OlegChausov/drug-llm-storage` | датасет с базами |
| `DEEP_SEEK_API_KEY` | пусто | только для ETL; рантайму не нужен |

---

## CPU-only / мало RAM

Приложение рассчитано на **одну модель**:

- **Одно имя модели = одна копия в RAM.** NER, ответ и градер — это три
  запроса, а не три модели. Оставляйте `MODEL_EXTRACT`/`MODEL_GRADER`
  пустыми, чтобы они наследовали `MODEL`.
- **Один `num_ctx` на все роли.** Ollama привязывает загруженный раннер к
  `num_ctx`; смесь `4096` и `8192` заставляет перезагружать модель между
  шагами.
- **KV-cache — главный расход памяти.** Для `qwen3:4b` это ~150 КБ на токен
  контекста: `4096` ≈ 0.6 ГБ, `8192` ≈ 1.2 ГБ.
- **Рассуждения не попадают в ответ** (`LLM_THINK=1`). Для `qwen3`
  `think=false` не убирает рассуждения: монолог остаётся в `content`.
- **Вызовы и запросы сериализуются** (`LLM_MAX_CONCURRENT=1`,
  `LLM_REQUESTS_CONCURRENT=1`), чтобы два пользователя не делили ядра и
  слоты KV-cache.

Настройте контейнер Ollama через `.env` (Compose передаёт эти переменные
сервису `ollama`), затем пересоздайте его:

```text
OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_NUM_PARALLEL=1
OLLAMA_CONTEXT_LENGTH=4096
OLLAMA_KEEP_ALIVE=30m
```

```bash
docker compose up -d ollama
```

`OLLAMA_NUM_THREADS` по умолчанию не задан: Ollama сама определяет CPU. Чтобы
зафиксировать число потоков, добавьте `OLLAMA_NUM_THREADS` в environment
сервиса `ollama` в `docker-compose.yml`.

Проверка: `docker compose exec ollama ollama ps`. Модель эмбеддингов живёт
**внутри процесса FastAPI** и конкурирует с Ollama за память; на машинах с
8 ГБ это обычно самое узкое место.

Для очень малой RAM используйте `qwen3:1.7b`:

```bash
docker compose exec ollama ollama pull qwen3:1.7b
# .env
MODEL=qwen3:1.7b
```

Качество ниже, но пайплайн продолжает работать.

---

## Данные

Готовая коллекция Qdrant и база Neo4j опубликованы как датасет Hugging Face:

<https://huggingface.co/datasets/OlegChausov/drug-llm-storage>

`storage-init` скачивает их в `./storage`. Папка не отслеживается git. Чтобы
принудительно скачать заново, удалите `storage/.ready` и выполните:

```bash
docker compose down
docker compose run --rm storage-init
docker compose up -d
```

### ETL

Пайплайн сборки графа (`Data_making/`) — **локальный** и не входит в этот
репозиторий. Он использует DeepSeek для извлечения сущностей и связей и
пишет `canonical_nodes.json` + `edges.json`, которые затем загружаются в
Neo4j. Рантайм приложения ничего из `Data_making/` не импортирует.

---

## Структура проекта

```text
LLM_app/
  main.py              # FastAPI и подключение статики
  config.py            # пути проекта и Jinja2-шаблоны
  llm.py               # ChatOllama, семафоры конкурентности
  routers/
    ui_lg.py           # /ui_lg и /widget
    ws_lg.py           # /ws_lg: reader + worker
  templates/
    index_lg.html      # полноэкранный чат
    widget.html        # встраиваемый виджет
  langgraph/
    intake.py          # #0 приём вопроса и склейка 0.5 с
    rag.py             # #1 extract_query, #2 retrieve
    context.py         # #3 журнал диалога
    generate.py        # #4 generate, #9 generate_web
    grader.py          # #5 grade
    web_search.py      # #7 поиск Tavily и форматирование
    stream.py          # #10 нарезка ответа по словам
    graph.py           # узлы и маршруты LangGraph
    turn.py            # run_turn: граф + commit + reply
    message.py         # Chunk / UserMessage / AssistantMessage
static/                # CSS, JS, логотип
assets/images/         # скриншоты и схема архитектуры
Dockerfile
docker-compose.yml     # storage-init + qdrant + neo4j + ollama (+ app в профиле "full")
requirements.txt
```

---

## Траблшутинг

| Симптом | Причина / решение |
|---|---|
| `env file .env not found` | выполните `cp .env.example .env` |
| `NEO4J_PASSWORD must be set in .env` | пароль пустой или отсутствует |
| `storage-init` завершился с ошибкой | нет интернета или лимит HF — задайте `HF_TOKEN`, затем `docker compose run --rm storage-init` |
| `app` не стартует, `neo4j` unhealthy | неверный пароль или образ Neo4j старее формата данных — проверьте `NEO4J_VERSION` |
| `Connection refused` к `11434` | контейнер `ollama` не запущен или порт занят Ollama на хосте — проверьте `docker compose ps` и `docker compose logs ollama`; при необходимости измените `OLLAMA_PORT` |
| `model not found` | модель не скачана в контейнер — см. шаг 4 (`docker compose exec ollama ollama pull $MODEL`) |
| Первый ответ долгий | скачивается модель эмбеддингов (~2 ГБ) |
| Порт занят | измените `OLLAMA_PORT`, `QDRANT_HTTP_PORT`, `NEO4J_HTTP_PORT` и т.п. в `.env` |
| Веб-ответ без списка аптек | на странице не было списка; ассистент вернёт ссылку, а не выдуманные адреса |

---

## Лицензия

Код распространяется по [MIT License](LICENSE).

Тексты инструкций и опубликованный снимок базы могут иметь свои условия;
перед распространением проверьте карточку датасета на Hugging Face.
