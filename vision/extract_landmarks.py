"""Stage 3: run MediaPipe over every downloaded video and save the RAW landmarks.
Run from the project root:
    python -m vision.extract_landmarks --limit 3      (test on 3 random videos; prints the time per video)
    python -m vision.extract_landmarks                (all videos; finished ones are skipped, so you can stop and resume)
    python -m vision.extract_landmarks --workers 4    (use 4 CPU cores to go faster)
    python -m vision.extract_landmarks --flip         (mirror every video first; saved in separate *_flipped files)

Output:
    data/processed/raw_landmarks/<split>/<label>/<video>.npy   one (frames, 144) array per video; NaN = not detected
    data/processed/landmark_quality.csv                        one row per video: how well were the hands found?
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from scripts.download_videos import local_path
from vision.features import frame_from_holistic

MANIFEST = Path("data/raw/asl_citizen_subset/manifest_core20.csv")


def quality_stats(arr, fps, total_frames):
    """How well did MediaPipe find the hands? (fractions of frames, 0 to 1)"""
    left = ~np.isnan(arr[:, :63]).all(axis=1)       # columns 0-62   = left hand
    right = ~np.isnan(arr[:, 63:126]).all(axis=1)   # columns 63-125 = right hand
    pose = ~np.isnan(arr[:, 126:]).all(axis=1)      # columns 126-143 = shoulders, elbows, wrists
    return {
        "frames": int(len(arr)),
        "fps": round(float(fps), 1),
        "seconds": round(total_frames / fps, 2) if fps else 0.0,
        "left_hand_frac": round(float(left.mean()), 3),
        "right_hand_frac": round(float(right.mean()), 3),
        "any_hand_frac": round(float((left | right).mean()), 3),
        "pose_frac": round(float(pose.mean()), 3),
    }


def extract_one(job):
    """Process ONE video. A fresh Holistic is made per video, because it remembers the previous frame."""
    src, dst, flip, complexity, stride = job
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return {"ok": False, "error": "cannot open video"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames, seen = [], 0
    with mp.solutions.holistic.Holistic(
            model_complexity=complexity, min_detection_confidence=0.5, min_tracking_confidence=0.5) as holo:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            seen += 1
            if (seen - 1) % stride:
                continue
            if flip:
                frame = cv2.flip(frame, 1)
            result = holo.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(frame_from_holistic(result))
    cap.release()
    if not frames:
        return {"ok": False, "error": "no frames could be read"}
    arr = np.array(frames, dtype=np.float32)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, arr)
    return {"ok": True, **quality_stats(arr, fps, seen)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only process this many random videos (for testing)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--stride", type=int, default=1, help="use every N-th frame (2 = twice as fast)")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2],
                    help="MediaPipe model size; must match what the live app uses")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--flip", action="store_true",
                    help="mirror every video before MediaPipe (only if the report shows the wrong hand dominant)")
    args = ap.parse_args()

    tag = "_flipped" if args.flip else ""            # flipped results never overwrite the normal ones
    out_dir = Path(f"data/processed/raw_landmarks{tag}")
    quality_csv = Path(f"data/processed/landmark_quality{tag}.csv")

    m = pd.read_csv(MANIFEST)
    if args.limit:
        m = m.sample(min(args.limit, len(m)), random_state=0)

    jobs, meta, rows, skipped = [], [], [], 0
    for r in m.itertuples():
        src = local_path(r)
        dst = out_dir / r.split / r.label / (src.stem + ".npy")
        info = {"split": r.split, "label": r.label, "participant": r.participant, "video_file": r.video_file}
        if not src.exists():
            rows.append({**info, "ok": False, "error": "video not downloaded"})
        elif dst.exists() and not args.overwrite:
            arr = np.load(dst)
            stats = quality_stats(arr, 0, 0)
            stats["fps"] = stats["seconds"] = None      # not known when a video is skipped
            rows.append({**info, "ok": True, **stats})
            skipped += 1
        else:
            jobs.append((src, dst, args.flip, args.complexity, args.stride))
            meta.append(info)

    print(f"{len(m)} videos in the list: {len(jobs)} to process, {skipped} already done, "
          f"{len(m) - len(jobs) - skipped} missing")
    started = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = pool.map(extract_one, jobs)
            for n, (info, res) in enumerate(zip(meta, results), 1):
                rows.append({**info, **res})
                if n % 10 == 0:
                    print(f"{n}/{len(jobs)} done, {time.time() - started:.0f}s")
    else:
        for n, (job, info) in enumerate(zip(jobs, meta), 1):
            res = extract_one(job)
            rows.append({**info, **res})
            print(f"{n}/{len(jobs)} {info['label']:9s} {time.time() - started:6.0f}s  "
                  f"{'ok' if res['ok'] else 'FAILED: ' + res['error']}")
    if jobs:
        print(f"\nprocessing took {time.time() - started:.0f}s, about {(time.time() - started) / len(jobs):.1f}s per video")

    q = pd.DataFrame(rows)
    out_csv = quality_csv.with_name(quality_csv.stem + "_test.csv") if args.limit else quality_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    q.to_csv(out_csv, index=False)

    good = q[q["ok"]]
    print(f"\nok: {len(good)}   failed or missing: {len(q) - len(good)}   (details in {out_csv})")
    if len(good):
        cols = ["frames", "seconds", "any_hand_frac", "left_hand_frac", "right_hand_frac", "pose_frac"]
        print("\naverage over videos:\n", good[cols].mean().round(2).to_string())
        print(f"\nvideos where hands were found in under 30% of frames: {(good['any_hand_frac'] < 0.3).sum()}")
        print("\nper sign (left/right = which hand was found):")
        print(good.groupby("label")[["any_hand_frac", "left_hand_frac", "right_hand_frac"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()