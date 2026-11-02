# LLM_app/routers/ws_lc.py

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import uuid
from LLM_app.chain_lc import stream_answer, clear_history

router = APIRouter()


@router.websocket("/ws_lc")
async def websocket_endpoint_lc(ws: WebSocket):
    await ws.accept()

    # сессия = это конкретное WS-соединение
    session_id = uuid.uuid4().hex

    try:
        while True:
            question = (await ws.receive_text()).strip()

            if question == "/reset":
                clear_history(session_id)
                await ws.send_text("[контекст сброшен]\n\n")
                continue

            try:
                async for token in stream_answer(question, session_id=session_id):
                    await ws.send_text(token)
            except WebSocketDisconnect:
                print(">>> ws_lc: клиент отключился во время стрима")
                return
            except Exception as e:
                print(f">>> ws_lc: ошибка стрима: {e}")
                try:
                    await ws.send_text(f"\n[ERROR] {e}")
                except WebSocketDisconnect:
                    return

    except WebSocketDisconnect:
        print(">>> клиент отключился")
    finally:
        # при закрытии WS — забываем историю этой сессии
        clear_history(session_id)