# LLM_app/routers/__init__.py


from .ws_lg import router as ws_lg_router
from .ui_lg import router as ui_lg_rourer
from .ui_lg import router1 as widget_router



all_routers = [
    ws_lg_router,
    ui_lg_rourer,
    widget_router,
    

]