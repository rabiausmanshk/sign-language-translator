
"""Extract MS-ASL training sign segments into raw MediaPipe landmarks.

Run from project root:
    python -m vision.extract_ms_asl --limit 10
    python -m vision.extract_ms_asl
"""

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from vision.features import frame_from_holistic


MANIFEST = Path("data/raw/ms_asl_subset/manifest_train.csv")

VIDEO_DIR = Path("data/raw/ms_asl_subset/videos/train")

OUTPUT_DIR = Path("data/processed/ms_asl/raw_landmarks/train")

QUALITY_FILE = Path("data/processed/ms_asl/landmark_quality.csv")


def quality_stats(arr):
    """Calculate landmark detection quality for one sign segment."""

    left = ~np.isnan(arr[:, :63]).all(axis=1)
    right = ~np.isnan(arr[:, 63:126]).all(axis=1)
    pose = ~np.isnan(arr[:, 126:]).all(axis=1)

    return {
        "frames": len(arr),
        "left_hand_frac": round(float(left.mean()), 3),
        "right_hand_frac": round(float(right.mean()), 3),
        "any_hand_frac": round(float((left | right).mean()), 3),
        "pose_frac": round(float(pose.mean()), 3),
    }


def extract_segment(cap, start_time, end_time, fps, frame_count):
    """Extract one annotated segment using a fresh Holistic tracker."""

    start_frame = max(0, int(round(start_time * fps)))
    end_frame = min(
        frame_count,
        max(start_frame + 1, int(round(end_time * fps))),
    )

    if start_frame >= frame_count or end_frame <= start_frame:
        raise ValueError("Annotation timestamps are outside the video.")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = []

    # A fresh tracker prevents state leaking between sign segments.
    with mp.solutions.holistic.Holistic(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:

        for _ in range(end_frame - start_frame):
            ok, frame = cap.read()

            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = holistic.process(rgb)

            frames.append(frame_from_holistic(result))

    if not frames:
        raise RuntimeError("No frames extracted from this segment.")

    arr = np.asarray(frames, dtype=np.float32)

    if arr.ndim != 2 or arr.shape[1] != 144:
        raise ValueError(f"Unexpected landmark shape: {arr.shape}")

    return arr, start_frame, end_frame


def save_report(records):
    """Save extraction progress after each processed segment."""

    QUALITY_FILE.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(records).to_csv(
        QUALITY_FILE,
        index=False,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of segments to process; 0 means all.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract segments even if output files already exist.",
    )

    args = parser.parse_args()

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    if not VIDEO_DIR.exists():
        raise FileNotFoundError(VIDEO_DIR)

    manifest = pd.read_csv(MANIFEST)

    # Process segments in video/time order to reduce repeated video opening.
    manifest = manifest.sort_values(
        ["video_id", "start_time"]
    ).reset_index(drop=True)

    if args.limit > 0:
        manifest = manifest.head(args.limit)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if QUALITY_FILE.exists():
        old_report = pd.read_csv(QUALITY_FILE)
        records = old_report.to_dict("records")
    else:
        records = []

    # Retain the latest report entry for each segment.
    report_by_key = {
        (
            str(r["video_id"]),
            str(r["label"]),
            float(r["start_time"]),
            float(r["end_time"]),
        ): r
        for r in records
    }

    print("MS-ASL LANDMARK EXTRACTION")
    print("--------------------------")
    print("Segments selected:", len(manifest))
    print("Unique videos:", manifest["video_id"].nunique())
    print("Output directory:", OUTPUT_DIR)
    print()

    counts = {
        "extracted": 0,
        "skipped": 0,
        "failed": 0,
    }

    current_video_id = None
    cap = None
    video_fps = 0
    frame_count = 0

    try:
        for index, row in manifest.iterrows():

            video_id = str(row["video_id"])
            label = str(row["label"])

            start_time = float(row["start_time"])
            end_time = float(row["end_time"])
            signer_id = str(row["participant"])

            video_path = VIDEO_DIR / f"{video_id}.mp4"

            # Filename uniquely identifies the annotated interval.
            destination = (
                OUTPUT_DIR
                / label
                / f"{video_id}_{label}_"
                  f"{start_time:.3f}_{end_time:.3f}.npy"
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            key = (
                video_id,
                label,
                start_time,
                end_time,
            )

            print(
                f"[{index + 1}/{len(manifest)}] "
                f"{video_id} | {label}"
            )

            if destination.exists() and not args.overwrite:
                try:
                    arr = np.load(destination, allow_pickle=False)

                    if arr.ndim != 2 or arr.shape[1] != 144:
                        raise ValueError("Invalid saved landmark shape.")

                    stats = quality_stats(arr)

                    record = {
                        "video_id": video_id,
                        "label": label,
                        "signer_id": signer_id,
                        "start_time": start_time,
                        "end_time": end_time,
                        "raw_landmark_path": str(destination),
                        "status": "skipped_existing",
                        **stats,
                    }

                    report_by_key[key] = record
                    counts["skipped"] += 1

                    print("  SKIP: existing valid landmark file")

                    save_report(list(report_by_key.values()))
                    continue

                except Exception as exc:
                    print(f"  Existing file invalid; re-extracting: {exc}")

                if not video_path.exists():
                    record = {
                    "video_id": video_id,
                    "label": label,
                    "signer_id": signer_id,
                    "start_time": start_time,
                    "end_time": end_time,
                    "raw_landmark_path": "",
                    "status": "missing_video",
                    "frames": 0,
                    "left_hand_frac": 0.0,
                    "right_hand_frac": 0.0,
                    "any_hand_frac": 0.0,
                    "pose_frac": 0.0,
                }

                report_by_key[key] = record
                counts["failed"] += 1

                print("  SKIP: source video unavailable")

                save_report(list(report_by_key.values()))
                continue

                      # Open each source video once, then seek between its segments.
            if video_id != current_video_id:

                if cap is not None:
                    cap.release()

                cap = cv2.VideoCapture(str(video_path))
                current_video_id = video_id

                video_fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if (
                    not cap.isOpened()
                    or video_fps <= 0
                    or frame_count <= 0
                ):
                    print("  SKIP: source video unreadable or invalid")

                    if cap is not None:
                        cap.release()

                    cap = None
                    current_video_id = None

                    record = {
                        "video_id": video_id,
                        "label": label,
                        "signer_id": signer_id,
                        "start_time": start_time,
                        "end_time": end_time,
                        "raw_landmark_path": "",
                        "status": "unreadable_video",
                        "frames": 0,
                        "left_hand_frac": 0.0,
                        "right_hand_frac": 0.0,
                        "any_hand_frac": 0.0,
                        "pose_frac": 0.0,
                    }

                    report_by_key[key] = record
                    counts["failed"] += 1
                    save_report(list(report_by_key.values()))
                    continue

                print(
                    f"  Video opened: {video_fps:.2f} FPS, "
                    f"{frame_count} frames"
                )

                print(
                    f"  Video opened: {video_fps:.2f} FPS, "
                    f"{frame_count} frames"
                )

            arr, start_frame, end_frame = extract_segment(
                cap,
                start_time,
                end_time,
                video_fps,
                frame_count,
            )

            np.save(destination, arr)

            stats = quality_stats(arr)

            record = {
                "video_id": video_id,
                "label": label,
                "signer_id": signer_id,
                "start_time": start_time,
                "end_time": end_time,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "raw_landmark_path": str(destination),
                "status": "extracted",
                **stats,
            }

            report_by_key[key] = record
            counts["extracted"] += 1

            print(
                f"  OK: frames={len(arr)} | "
                f"hands={stats['any_hand_frac']:.2f} | "
                f"pose={stats['pose_frac']:.2f}"
            )

            # Save progress immediately after each successful segment.
            save_report(list(report_by_key.values()))

    except Exception as exc:
        counts["failed"] += 1
        print(f"\nEXTRACTION ERROR: {exc}")
        raise

    finally:
        if cap is not None:
            cap.release()

        save_report(list(report_by_key.values()))

    print("\nEXTRACTION SUMMARY")
    print("------------------")
    print("Newly extracted:", counts["extracted"])
    print("Skipped existing:", counts["skipped"])
    print("Failed during run:", counts["failed"])
    print("Report:", QUALITY_FILE)


if __name__ == "__main__":
    main()
