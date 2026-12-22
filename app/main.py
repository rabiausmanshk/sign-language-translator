"""GUI backend (Kainat). Run from repo root:  uvicorn app.main:app --reload
Open http://127.0.0.1:8000

The CAMERA now runs in the browser: the page opens the webcam, runs MediaPipe
Holistic there (the Computer Graphics skeleton is drawn on the page) and sends
the 144 landmark numbers of every frame to /ws. This server only cuts the
frames into signs, runs the sign model, and builds the sentence. Because the
server never needs a webcam, the same app runs on a laptop and online.

/ws      = landmark frames in, predictions + sentence out
/ws/mock = fake stream for GUI testing without a camera
/health  = "ok" (used by the hosting service to see that the app is up)
"""
import asyncio
import json
import math
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from app.mock.fake_stream import MockSession, fake_stream
from common.contracts import make_prediction
from app.recognition import SignRecognition
from app.inference_wrist_relative import SignPredictor as WristRelativePredictor
from context.sentence_builder import SentenceBuilder
from context.llm_sentence import make_sentence
from vision.features import FEAT_DIM

app = FastAPI(title="Sign Language Translator")

# A sentence is finished when no hand has been seen for this long.
SENTENCE_PAUSE_SECONDS = 5.0

# Below this confidence the app does not guess. It shows the top 3 signs and
# asks the user which one they meant (or lets them sign again).
ASK_BELOW_CONFIDENCE = 0.5

STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def cache_mediapipe(request, call_next):
    """The MediaPipe files (about 30 MB) never change: let the browser keep them for a year."""
    response = await call_next(request)
    if request.url.path.startswith("/static/mediapipe/") and response.status_code == 200:
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return response

_predictor = None


def get_predictor():
    """Load the sign model once and share it between all visitors."""
    global _predictor
    if _predictor is None:
        _predictor = WristRelativePredictor()
    return _predictor


def frame_from_json(values):
    """144 numbers from the browser (null = not detected) -> float32 array with NaN."""
    if not isinstance(values, list) or len(values) != FEAT_DIM:
        return None
    try:
        return np.array(
            [math.nan if v is None else float(v) for v in values],
            dtype=np.float32,
        )
    except (TypeError, ValueError):
        return None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return PlainTextResponse("ok")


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
    """Landmark frames in; predictions, sentence and history out."""
    await sock.accept()

    recognition = SignRecognition(predictor=await asyncio.to_thread(get_predictor))
    # Sentence ends are handled by the timer below (hands down for
    # SENTENCE_PAUSE_SECONDS), because a whole sign takes longer than the
    # builder's own pause.
    builder = SentenceBuilder(pause_seconds=float("inf"))
    state = {"last_prediction": None, "last_hand": time.monotonic(), "ask": None}
    send_lock = asyncio.Lock()

    async def send(message):
        async with send_lock:
            await sock.send_json(message)

    def message(extra=None, context=None):
        data = {
            "prediction": state["last_prediction"],
            "context": context if context is not None else builder.output(),
            "history": list(reversed(builder.history)),
            "ask": state["ask"],        # None, or {"options": [...]} = "which sign did you mean?"
        }
        data.update(extra or {})
        return data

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

    async def sentence_timer():
        """Hands down long enough after some words: finish the sentence."""
        while True:
            await asyncio.sleep(0.5)
            hands_down_for = time.monotonic() - state["last_hand"]
            if state["ask"]:
                continue                 # wait while the user picks what they meant
            if builder.words and hands_down_for > SENTENCE_PAUSE_SECONDS:
                finished = await finish_sentence()
                await send(message({"finished": finished}))

    async def handle_frame(values):
        frame = frame_from_json(values)
        if frame is None:
            return
        if not np.isnan(frame[:126]).all():
            state["last_hand"] = time.monotonic()

        prediction = await asyncio.to_thread(recognition.add_frame, frame)
        if prediction is None:
            return

        state["last_prediction"] = prediction
        if prediction["confidence"] < ASK_BELOW_CONFIDENCE:
            # Too unsure to guess: ask the user instead of adding a word.
            state["ask"] = {"options": [s for s, _ in prediction["top3"]][:3]}
            await send(message())
            return
        state["ask"] = None
        context = builder.add(prediction)
        await send(message(context=context))

    async def read_messages():
        while True:
            raw = await sock.receive_text()

            try:
                data = json.loads(raw)
            except ValueError:
                continue

            if not isinstance(data, dict):
                continue

            if "frame" in data:
                await handle_frame(data["frame"])
                continue

            action = data.get("action")

            if action == "undo":
                await send(message(context=builder.undo()))
            elif action == "clear":
                await send(message(context=builder.clear()))
            elif action == "finish":
                finished = await finish_sentence()
                await send(message({"finished": finished}))
            elif action == "pick":
                # The user chose the sign they meant from the "did you mean" list.
                options = (state["ask"] or {}).get("options", [])
                sign = data.get("sign")
                state["ask"] = None
                if sign in options:
                    last = state["last_prediction"] or {}
                    state["last_hand"] = time.monotonic()   # give 5 s more before the sentence ends
                    chosen = make_prediction(sign, 1.0, [(sign, 1.0)], last.get("timestamp", 0.0))
                    # prediction None: keep the page from showing the old "not sure" result again
                    await send(message({"prediction": None}, context=builder.add(chosen)))
                else:
                    await send(message({"prediction": None}))
            elif action == "skip":
                # None of the options: forget this sign, the user signs it again.
                state["ask"] = None
                state["last_hand"] = time.monotonic()
                await send(message({"prediction": None}))
            elif action == "camera_off":
                recognition.reset()

    tasks = [
        asyncio.create_task(read_messages()),
        asyncio.create_task(sentence_timer()),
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
