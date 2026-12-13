import csv
import multiprocessing as mproc
import os
import time
from collections import Counter, defaultdict

import cv2
import mediapipe as mp
import numpy as np

from scripts.download_videos import safe_name
from vision.features import frame_from_holistic, preprocess

RAW_ROOT = os.path.join("data", "raw", "asl_citizen_subset")
MANIFEST = os.path.join(RAW_ROOT, "manifest_core20.csv")
OUT_DIR = os.path.join("data", "processed")
OUT_NPZ = os.path.join(OUT_DIR, "features_core20.npz")
OUT_LOG = os.path.join(OUT_DIR, "extraction_log.csv")


def extract_one(path):
    """Return (processed (32,144), n_frames, left_rate, right_rate, pose_rate) or None."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    feats = []
    left = right = pose = 0
    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            left += bool(res.left_hand_landmarks)
            right += bool(res.right_hand_landmarks)
            pose += bool(res.pose_landmarks)
            feats.append(frame_from_holistic(res))
    cap.release()
    n = len(feats)
    if n == 0:
        return None
    proc = preprocess(np.asarray(feats, dtype=np.float32))
    return proc, n, left / n, right / n, pose / n


def work(path):
    try:
        return extract_one(path)
    except Exception as e:
        print("  ERROR", os.path.basename(path), e)
        return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(MANIFEST, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        r["path"] = os.path.join(RAW_ROOT, "videos", r["split"], r["label"], safe_name(r["video_file"]))
    missing = [r["path"] for r in rows if not os.path.isfile(r["path"])]
    print(f"Manifest rows: {len(rows)} | missing files: {len(missing)}")
    for p in missing[:5]:
        print("  missing:", p)

    todo = [r for r in rows if os.path.isfile(r["path"])]
    n_workers = max(1, min(4, os.cpu_count() or 1))
    print(f"Extracting {len(todo)} videos with {n_workers} workers...")

    X, y, split, part, vid, log = [], [], [], [], [], []
    failed = 0
    t0 = time.time()

    with mproc.Pool(n_workers) as pool:
        results = pool.imap(work, [r["path"] for r in todo], chunksize=1)
        for i, (r, out) in enumerate(zip(todo, results), 1):
            if out is None:
                failed += 1
                log.append([r["split"], r["label"], r["participant"], r["video_file"], 0, 0, 0, 0, "failed"])
            else:
                proc, n, lr, rr, pr = out
                X.append(proc)
                y.append(r["label"])
                split.append(r["split"])
                part.append(r["participant"])
                vid.append(r["video_file"])
                log.append([r["split"], r["label"], r["participant"], r["video_file"], n,
                            round(lr, 3), round(rr, 3), round(pr, 3), "ok"])
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done | {time.time() - t0:.0f}s elapsed")

    X = np.stack(X).astype(np.float32)
    np.savez_compressed(
        OUT_NPZ, X=X, y=np.array(y), split=np.array(split),
        participant=np.array(part), video_file=np.array(vid),
    )
    with open(OUT_LOG, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "label", "participant", "video_file", "frames",
                    "left_rate", "right_rate", "pose_rate", "status"])
        w.writerows(log)

    print("\n--- SUMMARY ---")
    print("Saved:", OUT_NPZ, "| X shape:", X.shape, "| failed:", failed)
    print("All finite:", bool(np.isfinite(X).all()))

    splits = sorted(set(split))
    counts = Counter(zip(y, split))
    print("\nVideos per label per split:")
    print("label".ljust(14) + "".join(s.ljust(8) for s in splits))
    for lab in sorted(set(y)):
        print(lab.ljust(14) + "".join(str(counts[(lab, s)]).ljust(8) for s in splits))

    ok = [l for l in log if l[8] == "ok"]
    print("\nMean detection rate: left %.2f | right %.2f | pose %.2f" % (
        np.mean([l[5] for l in ok]), np.mean([l[6] for l in ok]), np.mean([l[7] for l in ok])))
    no_hands = [l[3] for l in ok if l[5] == 0 and l[6] == 0]
    low_pose = [l[3] for l in ok if l[7] < 0.9]
    print("Videos with NO hand detected at all:", len(no_hands))
    print("Videos with pose rate < 0.9:", len(low_pose))
    for name in no_hands[:5]:
        print("  no-hands:", name)

    sp = defaultdict(set)
    for s, p in zip(split, part):
        sp[s].add(p)
    names = list(sp)
    print("\nSigner overlap between splits:")
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            print(f"  {names[a]} & {names[b]}:", len(sp[names[a]] & sp[names[b]]))


if __name__ == "__main__":
    main()
