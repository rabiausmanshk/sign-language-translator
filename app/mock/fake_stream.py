"""Fake Vision + Context output so the GUI can be built before the real parts exist.

It tells a short story using ONLY our 20 labels:
  hello, me, want, drink (not sure), water, please, thankyou
Each step is: (sign, confidence, top3, sentence so far, suggestions).
"""
import asyncio
from common.contracts import make_prediction, make_context_output

SCRIPT = [
    ("hello", 0.95, [("hello", 0.95), ("bye", 0.03), ("please", 0.02)],
     "Hello!", ["me", "you"]),
    ("me", 0.91, [("me", 0.91), ("you", 0.06), ("what", 0.03)],
     "Hello! I", ["want", "need", "go"]),
    ("want", 0.88, [("want", 0.88), ("need", 0.09), ("go", 0.03)],
     "Hello! I want", ["water", "eat", "drink"]),
    # Low confidence (< 0.6): the page should show "Not sure, did you mean ...?"
    ("drink", 0.50, [("drink", 0.50), ("eat", 0.30), ("water", 0.20)],
     "Hello! I want to drink.", ["water"]),
    ("water", 0.90, [("water", 0.90), ("drink", 0.07), ("home", 0.03)],
     "Hello! I want water.", ["please", "thankyou"]),
    ("please", 0.86, [("please", 0.86), ("sorry", 0.10), ("help", 0.04)],
     "Hello! I want water, please.", []),            # empty suggestions
    ("thankyou", 0.93, [("thankyou", 0.93), ("please", 0.05), ("bye", 0.02)],
     "Hello! I want water, please. Thank you!", []),
]


async def fake_stream():
    raw = []
    t = 0.0
    while True:
        for sign, conf, top3, sentence, sugg in SCRIPT:
            raw.append(sign)
            yield {
                "prediction": make_prediction(sign, conf, top3, timestamp=t),
                "context": make_context_output(sentence, sugg, raw[-6:]),
            }
            t += 1.5
            await asyncio.sleep(1.5)
        raw = []