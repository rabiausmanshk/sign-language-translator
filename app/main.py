"""GUI backend (Kainat). Run from repo root:  uvicorn app.main:app --reload
Open http://127.0.0.1:8000
/video = webcam with live skeleton drawn (the Computer Graphics part)
/ws    = predictions + sentence (fake now, real after integration)
"""
import asyncio
import json
import time
import threading
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from app.mock.fake_stream import MockSession, fake_stream
from app.recognition import SignRecognition
from app.inference_wrist_relative import SignPredictor as WristRelativePredictor
from common.config import FLIP_INPUT
from context.sentence_builder import SentenceBuilder
from context.llm_sentence import make_sentence
from vision.features import frame_from_holistic

app = FastAPI(title="Sign Language Translator")

# A sentence is finished when no hand has been seen for this long.
SENTENCE_PAUSE_SECONDS = 5.0

# Updated by the camera loop; read by /ws to know when the hands went down.
last_hand_seen = {"time": 0.0}
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")

class PredictionHub:
    """Share the newest camera prediction safely with WebSocket clients."""

    def __init__(self):
        self.condition = threading.Condition()
        self.version = 0
        self.prediction = None

    def publish(self, prediction):
        with self.condition:
            self.prediction = prediction
            self.version += 1
            self.condition.notify_all()

    def current_version(self):
        with self.condition:
            return self.version

    def wait_for_update(self, last_version, timeout=0.5):
        with self.condition:
            self.condition.wait_for(
                lambda: self.version > last_version,
                timeout=timeout,
            )

            if self.version <= last_version:
                return last_version, None

            return self.version, self.prediction


prediction_hub = PredictionHub()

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
            while True:
                yield _jpeg_part(_message_frame("No camera found"))
                time.sleep(1)

        import mediapipe as mp

        mp_h = mp.solutions.holistic
        draw = mp.solutions.drawing_utils
        styles = mp.solutions.drawing_styles
        hand_style = styles.get_default_hand_landmarks_style()

        recognition = SignRecognition(predictor=WristRelativePredictor())
        lost_hand_frames = 0
        MAX_LOST_HAND_FRAMES = 8
        with mp_h.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holo:

            while True:
                ok, frame = cap.read()

                if not ok:
                    yield _jpeg_part(
                        _message_frame("Camera stopped sending pictures")
                    )
                    break

                if FLIP_INPUT:
                    frame = cv2.flip(frame, 1)

                res = holo.process(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )

                # Extract the 144 landmark features.
                landmark_frame = frame_from_holistic(res)

                # Accept either one or both detected hands.
                has_hand = (
                    res.left_hand_landmarks is not None
                    or res.right_hand_landmarks is not None
                )

                if has_hand:
                     lost_hand_frames = 0
                     last_hand_seen["time"] = time.monotonic()

                prediction = recognition.add_frame(landmark_frame)

                if prediction is not None:
                    prediction_hub.publish(prediction)
                else:
                 lost_hand_frames += 1

                 if lost_hand_frames > MAX_LOST_HAND_FRAMES:
                  recognition.reset()

                # Draw the landmarks on the camera image.
                draw.draw_landmarks(
                    frame, res.pose_landmarks, mp_h.POSE_CONNECTIONS
                )
                draw.draw_landmarks(
                    frame, res.left_hand_landmarks,
                    mp_h.HAND_CONNECTIONS, hand_style
                )
                draw.draw_landmarks(
                    frame, res.right_hand_landmarks,
                    mp_h.HAND_CONNECTIONS, hand_style
                )

                show = frame if FLIP_INPUT else cv2.flip(frame, 1)

                if not has_hand:
                    cv2.putText(
                        show, "Show your hands", (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 200, 255), 2, cv2.LINE_AA
                    )

                yield _jpeg_part(show)

    finally:
        cap.release() # runs when the browser closes the stream (Stop camera)


@app.get("/video")
def video():
    return StreamingResponse(mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


# ---------- /ws: JSON messages to the page, commands back from the page ----------

@app.websocket("/ws/mock")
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


@app.websocket("/ws")
async def real_ws(sock: WebSocket):
    """Send real webcam predictions and context updates to the browser."""
    await sock.accept()

    # Sentence ends are handled below (hands down for SENTENCE_PAUSE_SECONDS),
    # because a whole sign now takes longer than the builder's own pause.
    builder = SentenceBuilder(pause_seconds=float("inf"))
    last_prediction = None
    send_lock = asyncio.Lock()

    async def send(message):
        async with send_lock:
            await sock.send_json(message)

    async def finish_sentence():
        """Finish the sentence; let the LLM rewrite it if a key is set."""
        words = list(builder.words)
        rule_sentence = builder.finish()
        if not rule_sentence:
            return ""
        sentence, source = await asyncio.to_thread(
            make_sentence, words, rule_sentence
        )
        builder.history[-1] = sentence
        print(f"[sentence] {words} -> {sentence!r} ({source})")
        return sentence

    async def push_predictions():
        nonlocal last_prediction

        # Start from the current version so old predictions are not replayed.
        version = prediction_hub.current_version()

        while True:
            version, prediction = await asyncio.to_thread(
                prediction_hub.wait_for_update,
                version,
                0.5,
            )

            if prediction is None:
                # Hands down long enough after some words: finish the sentence.
                hands_down_for = time.monotonic() - last_hand_seen["time"]
                if builder.words and hands_down_for > SENTENCE_PAUSE_SECONDS:
                    finished = await finish_sentence()
                    await send({
                        "prediction": last_prediction,
                        "context": builder.output(),
                        "history": list(reversed(builder.history)),
                        "finished": finished,
                    })
                continue

            last_prediction = prediction
            context = builder.add(prediction)

            await send({
                "prediction": prediction,
                "context": context,
                "history": list(reversed(builder.history)),
            })

    async def read_commands():
        while True:
            raw = await sock.receive_text()

            try:
                data = json.loads(raw)
            except ValueError:
                continue

            if not isinstance(data, dict):
                continue

            action = data.get("action")

            if action == "undo":
                context = builder.undo()
            elif action == "clear":
                context = builder.clear()
            elif action == "finish":
                finished = await finish_sentence()
                await send({
                    "prediction": last_prediction,
                    "context": builder.output(),
                    "history": list(reversed(builder.history)),
                    "finished": finished,
                })
                continue
            else:
                continue

            await send({
                "prediction": last_prediction,
                "context": context,
                "history": list(reversed(builder.history)),
            })

    tasks = [
        asyncio.create_task(push_predictions()),
        asyncio.create_task(read_commands()),
    ]

    try:
        done, _ = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_COMPLETED,
        )

        for task in done:
            exc = task.exception()
            if exc and not isinstance(
                exc, (WebSocketDisconnect, RuntimeError)
            ):
                raise exc

    finally:
        for task in tasks:
            task.cancel()

        await asyncio.gather(*tasks, return_exceptions=True)
