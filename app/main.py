"""GUI backend (Kainat). Run from repo root:  uvicorn app.main:app --reload
Open http://127.0.0.1:8000
/video = webcam with live skeleton drawn (the Computer Graphics part)
/ws    = predictions + sentence (fake now, real after integration)
"""
import asyncio
import json
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.mock.fake_stream import MockSession, fake_stream
from common.config import FLIP_INPUT

app = FastAPI(title="Sign Language Translator")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


# ---------- /video: camera + skeleton as MJPEG ----------

def _jpeg_part(frame):
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"


def _message_frame(text):
    """A dark 640x480 picture with a message, used when there is no camera."""
    frame = np.full((480, 640, 3), 30, dtype=np.uint8)
    cv2.putText(frame, text, (40, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(frame, "Check that no other app is using the webcam.", (40, 275),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
    return frame


def mjpeg():
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            # No webcam: keep sending a message picture so the page explains the problem instead of breaking.
            while True:
                yield _jpeg_part(_message_frame("No camera found"))
                time.sleep(1)

        import mediapipe as mp            # imported here so the rest of the app works even without it
        mp_h, draw, styles = mp.solutions.holistic, mp.solutions.drawing_utils, mp.solutions.drawing_styles
        hand_style = styles.get_default_hand_landmarks_style()
        with mp_h.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holo:
            while True:
                ok, frame = cap.read()
                if not ok:
                    yield _jpeg_part(_message_frame("Camera stopped sending pictures"))
                    break
                if FLIP_INPUT:
                    frame = cv2.flip(frame, 1)
                res = holo.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                draw.draw_landmarks(frame, res.pose_landmarks, mp_h.POSE_CONNECTIONS)
                draw.draw_landmarks(frame, res.left_hand_landmarks, mp_h.HAND_CONNECTIONS, hand_style)
                draw.draw_landmarks(frame, res.right_hand_landmarks, mp_h.HAND_CONNECTIONS, hand_style)
                show = frame if FLIP_INPUT else cv2.flip(frame, 1)     # mirror, so it feels like a mirror
                if res.left_hand_landmarks is None and res.right_hand_landmarks is None:
                    cv2.putText(show, "Show your hands", (16, 36), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (0, 200, 255), 2, cv2.LINE_AA)
                yield _jpeg_part(show)
    finally:
        cap.release()                     # runs when the browser closes the stream (Stop camera)


@app.get("/video")
def video():
    return StreamingResponse(mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


# ---------- /ws: JSON messages to the page, commands back from the page ----------

@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    session = MockSession()            # one fake sentence per browser tab
    send_lock = asyncio.Lock()         # two tasks send on the same socket, so take turns

    async def send(message):
        async with send_lock:
            await sock.send_json(message)

    async def push_predictions():
        async for item in fake_stream(session):
            await send(item)

    async def read_commands():
        while True:
            text = await sock.receive_text()          # contract 3: {"action": "undo" | "clear" | "finish"}
            try:
                data = json.loads(text)
            except ValueError:
                continue                              # not JSON: ignore it, never crash
            action = data.get("action") if isinstance(data, dict) else None
            if session.handle(action) and session.last_prediction:
                await send(session.message())         # show the result right away

    tasks = [asyncio.create_task(push_predictions()), asyncio.create_task(read_commands())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            exc = t.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, RuntimeError)):
                raise exc
    finally:
        for t in tasks:
            t.cancel()
