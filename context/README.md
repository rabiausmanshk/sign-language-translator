# Context engine (`context/`)

Turns the signs recognised by the vision model into a proper English sentence, one sign at a time.

    "me", "want", "water"   ->   "I want water."

It uses only plain Python. It needs no camera, no model and no internet.

## Files

| File | What it is |
|---|---|
| `context/sentence_builder.py` | The engine (class `SentenceBuilder`). This is the only file the backend needs. |
| `context/tests/test_acceptance.py` | The 47 acceptance tests (written by Rabia). |
| `docs/context_notes.md` | Short notes on how the engine works. |

## What to call from the backend

```python
from context.sentence_builder import SentenceBuilder

builder = SentenceBuilder(min_conf=0.6, rescue_conf=0.35, pause_seconds=3.0)   # all three are optional
```

Create **one `SentenceBuilder` per connected user / WebSocket session**. It keeps the current sentence inside.

| Method | What it does | Returns |
|---|---|---|
| `builder.add(prediction)` | Give it one prediction. It accepts or ignores it. | Contract 2 dict |
| `builder.undo()` | Remove the last word. | Contract 2 dict |
| `builder.clear()` | Empty the current words (history is kept). | Contract 2 dict |
| `builder.finish()` | End the sentence: save it in `history`, start a new one. | the finished sentence (a string, `""` if empty) |
| `builder.output()` | Current result, adds nothing. | Contract 2 dict |
| `builder.words` | List of accepted labels in the current sentence. | list |
| `builder.history` | List of finished sentences. | list |

## Input (Contract 1, one prediction)

```json
{"sign": "want", "confidence": 0.88,
 "top3": [["want", 0.88], ["need", 0.07], ["go", 0.02]], "timestamp": 3.2}
```

- `sign` must be one of the 20 labels: hello, bye, please, thankyou, sorry, yes, no, me, you, want, need, go, help, eat, drink, water, home, bathroom, what, where.
- `confidence` is between 0 and 1.
- `timestamp` is in **seconds** and should increase. The pause rule depends on it.
- The engine uses `sign`, `confidence` and `timestamp`. It does not read `top3`.

## Output (Contract 2)

```json
{"sentence": "I want water.", "suggestions": ["please"], "raw_signs": ["me", "want", "water"]}
```

- `sentence`: the current sentence (`""` when there are no words).
- `suggestions`: up to 3 likely next signs, valid labels only, no repeats, never the sign just given.
- `raw_signs`: the accepted labels so far.

## Example

```python
b = SentenceBuilder()
b.add({"sign": "me",    "confidence": 0.90, "top3": [["me", 0.90]],    "timestamp": 0.0})
# {'sentence': 'Me.',            'suggestions': ['want', 'need', 'go'],    'raw_signs': ['me']}
b.add({"sign": "want",  "confidence": 0.85, "top3": [["want", 0.85]],  "timestamp": 1.0})
# {'sentence': 'I want.',        'suggestions': ['water', 'eat', 'drink'], 'raw_signs': ['me', 'want']}
b.add({"sign": "water", "confidence": 0.90, "top3": [["water", 0.90]], "timestamp": 2.0})
# {'sentence': 'I want water.',  'suggestions': ['please'],               'raw_signs': ['me', 'want', 'water']}
```

More sentences it produces: `me want eat` -> "I want to eat." / `me go home` -> "I am going home." /
`you want water` -> "Do you want water?" / `where bathroom` -> "Where is the bathroom?" /
`hello me need help` -> "Hello! I need help." / `water please` -> "Water, please."
If there is no rule for the words, they are joined: `water home` -> "Water home."

## Controls and low-confidence cases (all handled)

- **Undo / clear / finish:** `undo()`, `clear()` and `finish()` work, and are safe on an empty sentence.
- **Low confidence:**
  - `confidence >= min_conf` (0.6): accepted.
  - between `rescue_conf` (0.35) and `min_conf`: accepted **only if** the sign is one of the current suggestions
    (for example "drink" at 0.45 after "me want" is accepted, "bye" at 0.45 is ignored).
  - below `rescue_conf`: ignored.
- **Repeats:** the same sign twice in a row is ignored.
- **Pause:** if more than `pause_seconds` (3.0) pass between two accepted signs, the current sentence is moved to
  `history` automatically and a new one starts.

## Using it in the backend (sketch)

```python
builder = SentenceBuilder()                       # once per session

context = builder.add(prediction)                 # for every Contract 1 prediction

# commands from the browser (Contract 3):
if action == "undo":   context = builder.undo()
if action == "clear":  context = builder.clear()
if action == "finish": builder.finish(); context = builder.output()   # finished text is builder.history[-1]

message = {"prediction": prediction, "context": context, "history": builder.history}
```

## Requirements

- Python 3.11 (the same environment as the rest of the project).
- No extra packages. The engine imports only `common/contracts.py` (`make_context_output`).
- `pytest` is needed only to run the tests (already in `requirements.txt`).

## Run the tests

From the project root, with the virtual environment active:

```
pytest context/tests/test_acceptance.py -q
```

Expected: `47 passed`.

## Limitations

- Limited vocabulary: 20 signs and the grammar rules for them. Unusual sign orders fall back to joining the words.
- It is rule based, so it does not understand meaning beyond those rules.
- It does not check that `sign` is a valid label. The backend should only send the 20 labels.
