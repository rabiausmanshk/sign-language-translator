"""Fake Vision + Context output so the GUI can be built before the real parts exist (owner: Kainat).

It tells two short "stories" with our 20 labels, over and over:
  1. hello, me, want, drink (NOT sure, 0.52), water, please   -> "Hello! I want water, please."
  2. where, bathroom (NOT sure, 0.57), bathroom, thankyou     -> "Where is the bathroom? Thank you."
At the end of each story the sentence is "finished" and moved into the history.

Every message has exactly the shapes from docs/TEAM_BRIEF.md:
  {"prediction": contract 1, "context": contract 2, "history": [finished sentences, newest first]}

The browser can send {"action": "undo" | "clear" | "finish"} (contract 3).
MockSession.handle() applies them to the fake sentence so the buttons can be tried out today.
Unknown actions are ignored, so the server never crashes on a bad message.
"""
import asyncio

from common.contracts import make_context_output, make_prediction

LOW_CONF = 0.6     # below this the sign is NOT added to the sentence (same rule as the context engine)
STEP_SECONDS = 1.5

# One step = (sign, confidence, top3, text added to the sentence, suggestions shown after this step)
STORY_WATER = [
    ("hello",  0.93, [("hello", 0.93), ("bye", 0.04), ("please", 0.02)],       "Hello!",    ["me", "you"]),
    ("me",     0.88, [("me", 0.88), ("you", 0.08), ("yes", 0.03)],             " I",        ["want", "need"]),
    ("want",   0.90, [("want", 0.90), ("need", 0.07), ("what", 0.02)],         " want",     ["water", "eat", "drink"]),
    ("drink",  0.52, [("drink", 0.52), ("water", 0.31), ("eat", 0.10)],        "",          ["water", "drink"]),
    ("water",  0.91, [("water", 0.91), ("drink", 0.06), ("eat", 0.02)],        " water",    ["please"]),
    ("please", 0.87, [("please", 0.87), ("thankyou", 0.09), ("sorry", 0.03)],  ", please.", []),
]
STORY_BATHROOM = [
    ("where",    0.89, [("where", 0.89), ("what", 0.08), ("home", 0.02)],       "Where",             ["bathroom", "home"]),
    ("bathroom", 0.57, [("bathroom", 0.57), ("home", 0.25), ("help", 0.11)],    "",                  ["bathroom", "home"]),
    ("bathroom", 0.86, [("bathroom", 0.86), ("home", 0.09), ("help", 0.03)],    " is the bathroom?", []),
    ("thankyou", 0.95, [("thankyou", 0.95), ("please", 0.03), ("hello", 0.01)], " Thank you.",      ["bye"]),
]
STORIES = [STORY_WATER, STORY_BATHROOM]


class MockSession:
    """The fake sentence for ONE browser tab: accepted signs, their text pieces, and finished sentences."""

    def __init__(self):
        self.signs = []        # accepted signs, e.g. ["hello", "me", "want"]
        self.pieces = []       # the text each accepted sign added (same length as self.signs)
        self.suggestions = []
        self.history = []      # finished sentences, newest first
        self.last_prediction = None
        self.clock = 0.0

    def sentence(self):
        return "".join(self.pieces).strip()

    def step(self, sign, conf, top3, piece, suggestions):
        """Pretend the vision part saw `sign`. Only confident signs go into the sentence."""
        self.clock = round(self.clock + STEP_SECONDS, 1)
        self.last_prediction = make_prediction(sign, conf, top3, timestamp=self.clock)
        if conf >= LOW_CONF:
            self.signs.append(sign)
            self.pieces.append(piece)
        self.suggestions = suggestions
        return self.message()

    def handle(self, action):
        """Contract 3 commands from the browser. Returns True if the action was understood."""
        if action == "undo":
            if self.signs:
                self.signs.pop()
                self.pieces.pop()
            self.suggestions = []
        elif action == "clear":
            self.signs, self.pieces, self.suggestions = [], [], []
        elif action == "finish":
            if self.sentence():
                self.history.insert(0, self.sentence())
                self.history = self.history[:20]
            self.signs, self.pieces, self.suggestions = [], [], []
        else:
            return False
        return True

    def message(self):
        return {
            "prediction": self.last_prediction,
            "context": make_context_output(self.sentence(), self.suggestions, self.signs),
            "history": list(self.history),
        }


async def fake_stream(session=None):
    """Yield one website message every STEP_SECONDS, forever."""
    session = session or MockSession()
    while True:
        for story in STORIES:
            for step in story:
                yield session.step(*step)
                await asyncio.sleep(STEP_SECONDS)
            session.handle("finish")          # end of the story: move the sentence into the history
