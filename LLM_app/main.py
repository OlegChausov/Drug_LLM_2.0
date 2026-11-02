
# LLM_app/main.py

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .config import STATIC_DIR
from .routers import all_routers


app = FastAPI()
# Путь к статике берётся из config.py (PROJECT_ROOT / "static"), а не
# пересчитывается здесь через dirname(dirname(abspath(__file__))): один
# источник правды для путей проекта.
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
else:
    print(f">>> WARN: каталог статики не найден: {STATIC_DIR}")


for r in all_routers:
    app.include_router(r)

