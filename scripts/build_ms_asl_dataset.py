
"""Build a separate fixed-length MS-ASL training dataset.

Uses only MS-ASL train annotations and extracted landmarks.
Does not modify ASL Citizen datasets or validation/test data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from vision.features import preprocess
from common.vocabulary import LABELS


MANIFEST_PATH = Path("data/raw/ms_asl_subset/manifest_train.csv")
QUALITY_PATH = Path("data/processed/ms_asl/landmark_quality.csv")

OUTPUT_DIR = Path("data/processed/ms_asl_dataset")
OUTPUT_PATH = OUTPUT_DIR / "train.npz"
REPORT_PATH = OUTPUT_DIR / "dataset_report.csv"

EXPECTED_SHAPE = (32, 144)


def main():
    print("=" * 55)
    print("MS-ASL TRAINING DATASET BUILDER")
    print("=" * 55)

    manifest = pd.read_csv(MANIFEST_PATH)
    quality = pd.read_csv(QUALITY_PATH)

    required_manifest = {
        "label", "participant", "video_id",
        "source_gloss", "start_time", "end_time",
    }
    required_quality = {
        "label", "video_id", "start_time", "end_time",
        "raw_landmark_path", "status", "any_hand_frac",
        "left_hand_frac", "right_hand_frac", "pose_frac",
    }

    if not required_manifest.issubset(manifest.columns):
        raise ValueError(
            f"Manifest missing columns: "
            f"{required_manifest - set(manifest.columns)}"
        )

    if not required_quality.issubset(quality.columns):
        raise ValueError(
            f"Quality report missing columns: "
            f"{required_quality - set(quality.columns)}"
        )

    if not set(manifest["label"]).issubset(set(LABELS)):
        raise ValueError("Unknown labels found in MS-ASL manifest.")

    # Only successfully extracted landmark records are eligible.
    quality = quality[
        quality["status"].isin(["extracted", "skipped_existing"])
    ].copy()

    # Match annotation records to extracted landmark records.
    keys = ["video_id", "label", "start_time", "end_time"]

    for frame in (manifest, quality):
        for col in ["start_time", "end_time"]:
            frame[col] = pd.to_numeric(frame[col], errors="raise").round(6)

    merged = manifest.merge(
        quality,
        on=keys,
        how="inner",
        validate="one_to_one",
        suffixes=("_manifest", "_quality"),
    )

    if merged.empty:
        raise RuntimeError("No extracted samples matched the manifest.")

    label_to_id = {label: i for i, label in enumerate(LABELS)}

    X_list = []
    y_list = []
    labels_list = []
    participants = []
    video_ids = []
    source_glosses = []
    sample_ids = []
    hand_fractions = []
    left_fractions = []
    right_fractions = []
    pose_fractions = []
    nan_fractions = []
    raw_frames = []
    report_rows = []

    print("\nMatched extracted samples:", len(merged))
    print("Preparing sequences...")

    errors = []

    for index, row in enumerate(merged.itertuples(index=False), 1):
        path = Path(row.raw_landmark_path)

        try:
            if not path.exists():
                raise FileNotFoundError(path)

            raw = np.load(path)

            if (
                raw.ndim != 2
                or raw.shape[1] != 144
                or len(raw) == 0
            ):
                raise ValueError(f"Invalid raw shape: {raw.shape}")

            if np.isinf(raw).any():
                raise ValueError("Raw landmarks contain infinity.")

            processed = preprocess(raw)

            if processed.shape != EXPECTED_SHAPE:
                raise ValueError(
                    f"Unexpected processed shape: {processed.shape}"
                )

            if not np.isfinite(processed).all():
                raise ValueError("Processed data contains non-finite values.")

            X_list.append(processed)
            y_list.append(label_to_id[row.label])
            labels_list.append(row.label)

            # Prefix signer IDs to keep datasets distinguishable.
            participants.append(f"msasl:{row.participant}")
            video_ids.append(row.video_id)
            source_glosses.append(row.source_gloss)
            sample_ids.append(str(path))

            hand_fractions.append(float(row.any_hand_frac))
            left_fractions.append(float(row.left_hand_frac))
            right_fractions.append(float(row.right_hand_frac))
            pose_fractions.append(float(row.pose_frac))
            nan_fractions.append(float(np.isnan(raw).sum() / raw.size))
            raw_frames.append(len(raw))

            report_rows.append({
                "label": row.label,
                "class_id": label_to_id[row.label],
                "participant": f"msasl:{row.participant}",
                "video_id": row.video_id,
                "source_gloss": row.source_gloss,
                "raw_landmark_path": str(path),
                "raw_frames": len(raw),
                "any_hand_frac": float(row.any_hand_frac),
                "left_hand_frac": float(row.left_hand_frac),
                "right_hand_frac": float(row.right_hand_frac),
                "pose_frac": float(row.pose_frac),
                "nan_fraction": float(np.isnan(raw).sum() / raw.size),
            })

        except Exception as error:
            errors.append(f"{path}: {error}")

        if index % 50 == 0 or index == len(merged):
            print(f"Processed {index}/{len(merged)}")

    if errors:
        print("\nDATASET BUILD FAILED")
        for error in errors[:20]:
            print("ERROR:", error)
        raise RuntimeError(
            f"{len(errors)} samples failed. No dataset saved."
        )

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)

    if X.shape[1:] != EXPECTED_SHAPE:
        raise RuntimeError(f"Unexpected final X shape: {X.shape}")

    if set(np.unique(y)) != set(range(len(LABELS))):
        raise RuntimeError("One or more vocabulary classes are missing.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        X=X,
        y=y,
        labels=np.asarray(labels_list, dtype=str),
        class_names=np.asarray(LABELS, dtype=str),
        participants=np.asarray(participants, dtype=str),
        video_ids=np.asarray(video_ids, dtype=str),
        source_glosses=np.asarray(source_glosses, dtype=str),
        sample_ids=np.asarray(sample_ids, dtype=str),
        hand_detection_fraction=np.asarray(hand_fractions, dtype=np.float32),
        left_hand_fraction=np.asarray(left_fractions, dtype=np.float32),
        right_hand_fraction=np.asarray(right_fractions, dtype=np.float32),
        pose_fraction=np.asarray(pose_fractions, dtype=np.float32),
        nan_fraction=np.asarray(nan_fractions, dtype=np.float32),
        raw_frames=np.asarray(raw_frames, dtype=np.int32),
        source=np.asarray(["MS-ASL"] * len(X), dtype=str),
    )

    report = pd.DataFrame(report_rows)
    report.to_csv(REPORT_PATH, index=False)

    print("\n" + "=" * 55)
    print("MS-ASL DATASET BUILD COMPLETED")
    print("=" * 55)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Classes:", len(LABELS))
    print("Unique signers:", len(set(participants)))
    print("\nSamples per class:")
    print(report.groupby("label").size().to_string())
    print("\nMean hand visibility:", round(float(np.mean(hand_fractions)), 3))
    print("All features finite:", bool(np.isfinite(X).all()))
    print("\nSaved:", OUTPUT_PATH)
    print("Quality report:", REPORT_PATH)


if __name__ == "__main__":
    main()
