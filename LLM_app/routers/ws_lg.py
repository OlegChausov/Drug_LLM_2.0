# LLM_app/routers/ws_lg.py

"""
WebSocket-сессия: два цикла, которые делят один сокет.

    reader  — принимает текст из браузера и кладёт его в #0 (`push`)
    worker  — ждёт готовый вопрос от #0 (`next_question`), проводит его по
              графу (`turn.run_turn`) и отправляет ответ кусками (#10)

Почему два цикла, а не один: пока worker занят генерацией, reader продолжает
читать сокет. Иначе браузер копит отправленное в TCP-буфере, а сервер не
замечает, что собеседник пишет.

Один ход целиком:

браузер                       сервер
────────                      ──────────────────────────────────────
нажал «Отправить»
  ws.send(text) ──────────►  ws_lg.reader: ws.receive_text()
                                   │
                                   ▼
                             intake.push(text)          ← intake.py (#0)
                                   │  strip, проверка пустоты, проверка full
                                   ▼
                             intake.next_question()     ← #0
                                   │  ждёт первое, добирает окно 0.5 с
                                   ▼
                             run_turn(ctx, question)    ← turn.py
                                   │  граф #1 → … → #9, commit в #3
                                   ▼
                             stream_answer(result.reply) ← stream.py (#10)
                                   │  #6 / #8 / #10 — готовый текст кусками
                                   ▼
                             ws.send_text(piece) ──────────►  браузер

`Context` создаётся на соединение: журнал живёт, пока открыт WebSocket.
Поэтому #0 и #3 — по одному объекту на сокет, и блокировки не нужны:
писатель всегда один.
"""


from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from LLM_app.langgraph import Context, QuestionIntake, stream_answer
from LLM_app.langgraph.turn import run_turn

router = APIRouter()


@router.websocket("/ws_lg")
async def websocket_endpoint_lg(ws: WebSocket) -> None:
    await ws.accept()
    intake = QuestionIntake()
    ctx = Context()

    async def reader() -> None:
        """Единственное место, где сообщения попадают в #0."""
        while True:
            try:
                text = await ws.receive_text()
            except WebSocketDisconnect:
                return
            if not intake.push(text):
                await ws.send_text("\n[очередь заполнена, дождитесь ответа]\n\n")

    async def worker() -> None:
        """Единственное место, где вызываются граф и отправка ответа."""
        while True:
            question = await intake.next_question()
            result = await run_turn(ctx, question)
            try:
                async for piece in stream_answer(result.reply):
                    await ws.send_text(piece)
            except (WebSocketDisconnect, RuntimeError):
                # RuntimeError — попытка отправить в уже закрытый сокет.
                return

    tasks = {asyncio.create_task(reader()), asyncio.create_task(worker())}
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            if task.cancelled():
                continue
            exc = task.exception()
            if exc is not None and not isinstance(exc, WebSocketDisconnect):
                print(f">>> ws_lg: {type(exc).__name__}: {exc}")
    finally:
        # Один цикл закончился — второй больше не нужен. Отмена worker'а
        # попадает в run_turn, и тот закрывает открытый ход в #3.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        print(
            f">>> ws_lg: соединение закрыто, "
            f"в очереди осталось {len(intake)}, {ctx.state}"
        )
