#config.py
from pathlib import Path

from starlette.templating import Jinja2Templates

# BASE_DIR — пакет LLM_app/: рядом с кодом лежат шаблоны.
BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"

# PROJECT_ROOT — корень репозитория: там статика (static/), Dockerfile, .env.
# Пути к шаблонам и статике считаются от одной точки, чтобы не расходились.
PROJECT_ROOT = BASE_DIR.parent
STATIC_DIR = PROJECT_ROOT / "static"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
