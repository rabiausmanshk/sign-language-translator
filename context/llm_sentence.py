"""Turn the list of signed words into one natural English sentence with an LLM.

Uses the Google Gemini API (free tier). The key is read from the .env file:
    LLM_API_KEY=your-key-here
    LLM_MODEL=gemini-3.1-flash-lite      (optional; this is the default)

If there is no key, no internet, or the answer looks wrong, the sentence from
the rule-based SentenceBuilder is used instead, so the app always works.
"""

import os
import re

import httpx
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-3.1-flash-lite"
TIMEOUT_SECONDS = 6.0

PROMPT = """You turn American Sign Language glosses into English.
The glosses below were recognised one by one from a webcam, in signing order.
Write ONE short, natural English sentence (or two very short ones) that says
what the signer means. Use every gloss, keep their meaning, and add only small
words (I, am, to, the, is, do, ...). Do not add new ideas. "me" means I/me,
"thankyou" means thank you, "bye" means goodbye.
Reply with the sentence only, no quotes and no explanation.

Glosses: {glosses}
Rule-based draft: {draft}"""


def llm_available():
    return bool(os.getenv("LLM_API_KEY", "").strip())


def make_sentence(words, rule_sentence):
    """Return (sentence, source). source is "llm" or "rules"."""
    if not words or not llm_available():
        return rule_sentence, "rules"

    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL
    body = {
        "contents": [{
            "parts": [{
                "text": PROMPT.format(glosses=" ".join(words), draft=rule_sentence),
            }],
        }],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 60},
    }

    try:
        response = httpx.post(
            API_URL.format(model=model),
            headers={"x-goog-api-key": os.environ["LLM_API_KEY"].strip()},
            json=body,
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        parts = response.json()["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts)
    except Exception as error:      # no internet, bad key, quota used up, odd reply
        print(f"[llm_sentence] using rule-based sentence ({type(error).__name__}: {error})")
        return rule_sentence, "rules"

    sentence = _clean(text)

    # Guard: one or two short lines only, otherwise keep the rule-based sentence.
    if not sentence or len(sentence.split()) > 3 * len(words) + 6:
        return rule_sentence, "rules"

    return sentence, "llm"


def _clean(text):
    text = text.strip().strip('"').strip("'").strip()
    text = re.sub(r"\s+", " ", text)
    if text and text[-1] not in ".!?":
        text += "."
    return text
