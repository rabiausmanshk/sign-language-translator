
"""Build a deduplicated MS-ASL train-only manifest for the project's 20 signs."""

import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import pandas as pd

SOURCE = Path("data/raw/ms_asl_metadata/MS-ASL/MS-ASL/MSASL_train.json")
OUTPUT = Path("data/raw/ms_asl_subset/manifest_train.csv")

# Map MS-ASL annotation glosses to the project's exact labels.
LABEL_MAP = {
    "hello": "hello",
    "bye": "bye",
    "please": "please",
    "thank you": "thankyou",
    "sorry": "sorry",
    "yes": "yes",
    "no": "no",
    "me": "me",
    "you": "you",
    "want": "want",
    "need": "need",
    "go": "go",
    "help": "help",
    "eat": "eat",
    "drink": "drink",
    "water": "water",
    "home": "home",
    "bathroom": "bathroom",
    "what": "what",
    "where": "where",
}


def video_id(url):
    """Extract canonical YouTube video ID, ignoring URL timestamp parameters."""
    return parse_qs(urlparse(url).query).get("v", [""])[0]


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    with open(SOURCE, encoding="utf-8") as f:
        annotations = json.load(f)

    rows = []

    for item in annotations:
        gloss = item["clean_text"].strip().lower()

        if gloss not in LABEL_MAP:
            continue

        vid = video_id(item["url"])

        if not vid:
            continue

        rows.append({
            "split": "train",
            "label": LABEL_MAP[gloss],
            "source_gloss": gloss,
            "participant": str(item["signer_id"]),
            "video_id": vid,
            "start_time": float(item["start_time"]),
            "end_time": float(item["end_time"]),
            "start_frame": int(item["start"]),
            "end_frame": int(item["end"]),
            "fps": float(item["fps"]),
            "video_url": f"https://www.youtube.com/watch?v={vid}",
            "ms_asl_class_id": int(item["label"]),
        })

    df = pd.DataFrame(rows)

    # One row per unique source video + sign + exact annotated interval.
    duplicate_key = [
        "video_id",
        "label",
        "start_time",
        "end_time",
    ]

    before = len(df)
    df = df.drop_duplicates(subset=duplicate_key, keep="first").copy()
    removed = before - len(df)

    df = df.sort_values(
        ["video_id", "start_time", "label"]
    ).reset_index(drop=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print("MS-ASL TRAIN MANIFEST")
    print("---------------------")
    print("Original selected rows:", before)
    print("Duplicate rows removed:", removed)
    print("Unique segments:", len(df))
    print("Unique videos:", df["video_id"].nunique())
    print("Unique signers:", df["participant"].nunique())
    print("Unique labels:", df["label"].nunique())
    print("\nSamples per label:")
    print(df["label"].value_counts().sort_index().to_string())
    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
