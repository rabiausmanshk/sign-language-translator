
"""Download unique MS-ASL source videos with resume and failure logging."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import pandas as pd


MANIFEST = Path("data/raw/ms_asl_subset/manifest_train.csv")
TEST_DIR = Path("data/raw/ms_asl_subset/test_downloads")
VIDEO_DIR = Path("data/raw/ms_asl_subset/videos/train")
REPORT = Path("data/raw/ms_asl_subset/download_report.csv")


def valid_video(path):
    """Check that OpenCV can open the downloaded video."""
    if not path.exists() or path.stat().st_size == 0:
        return False

    cap = cv2.VideoCapture(str(path))
    valid = cap.isOpened()

    if valid:
        valid = (
            cap.get(cv2.CAP_PROP_FPS) > 0
            and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0
        )

    cap.release()
    return valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum videos to process; 0 means all videos.",
    )
    args = parser.parse_args()

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    df = pd.read_csv(MANIFEST)
    video_ids = df["video_id"].drop_duplicates().tolist()

    if args.limit > 0:
        video_ids = video_ids[:args.limit]

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    report = []

    if REPORT.exists():
        old = pd.read_csv(REPORT)
        report = old.to_dict("records")

    print(f"Videos selected: {len(video_ids)}")
    print(f"Output directory: {VIDEO_DIR}\n")

    for index, video_id in enumerate(video_ids, start=1):
        destination = VIDEO_DIR / f"{video_id}.mp4"
        test_copy = TEST_DIR / f"{video_id}.mp4"

        print(f"[{index}/{len(video_ids)}] {video_id}")

        if valid_video(destination):
            status = "already_valid"
            print("  SKIP: already downloaded and verified")

        else:
            destination.unlink(missing_ok=True)

            if valid_video(test_copy):
                shutil.copy2(test_copy, destination)
                status = "copied_from_test"
                print("  REUSED: copied verified test download")

            else:
                command = [
                    sys.executable,
                    "-m",
                    "yt_dlp",
                    "--no-playlist",
                    "--retries", "2",
                    "--fragment-retries", "2",
                    "--socket-timeout", "20",
                    "-f", "134",
                    "-o", str(destination),
                    f"https://www.youtube.com/watch?v={video_id}",
                ]

                try:
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )

                    if valid_video(destination):
                        status = "downloaded"
                        print("  OK: downloaded and verified")
                    else:
                        status = "failed"
                        print("  FAILED: download or verification failed")

                        if result.stderr:
                            print(result.stderr[-1000:])

                except subprocess.TimeoutExpired:
                    status = "timeout"
                    print("  TIMEOUT: moving to next video")

                except Exception as exc:
                    status = "error"
                    print(f"  ERROR: {exc}")

        report.append({
            "video_id": video_id,
            "status": status,
            "file": str(destination) if valid_video(destination) else "",
        })

        # Save progress after every video.
        pd.DataFrame(report).drop_duplicates(
            subset=["video_id"],
            keep="last",
        ).to_csv(REPORT, index=False)

    final = pd.DataFrame(report).drop_duplicates(
        subset=["video_id"],
        keep="last",
    )

    print("\nDOWNLOAD SUMMARY")
    print("----------------")
    print(final["status"].value_counts().to_string())
    print("\nReport:", REPORT)
    print("Verified videos:", sum(valid_video(VIDEO_DIR / f"{v}.mp4") for v in video_ids))


if __name__ == "__main__":
    main()
