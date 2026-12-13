import time
import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    raise SystemExit(1)

left = right = pose = total = 0
start = time.time()
duration = 10

mp_draw = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

print("Raise ONLY your actual RIGHT hand.")
print("Keep your head, shoulders and elbows visible.")
print("Wave slowly for 10 seconds. Press Q to stop.")

try:
    with mp_holistic.Holistic(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holo:

        while time.time() - start < duration:
            ok, frame = cap.read()

            if not ok:
                print("ERROR: Could not read webcam frame.")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holo.process(rgb)

            total += 1

            if results.pose_landmarks:
                pose += 1
                mp_draw.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_holistic.POSE_CONNECTIONS
                )

            if results.left_hand_landmarks:
                left += 1
                mp_draw.draw_landmarks(
                    frame,
                    results.left_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS
                )

            if results.right_hand_landmarks:
                right += 1
                mp_draw.draw_landmarks(
                    frame,
                    results.right_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS
                )

            remaining = max(0, duration - int(time.time() - start))
            cv2.putText(
                frame,
                f"Time left: {remaining}s | Pose: {pose} | L: {left} | R: {right}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.imshow("Raw webcam - raise YOUR RIGHT hand", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("\n--- WEBCAM HAND-LABEL RESULTS ---")
print("Total frames:", total)
print("Pose detected:", pose)
print("Left hand detected:", left)
print("Right hand detected:", right)

if total:
    print("Pose detection fraction:", round(pose / total, 3))
    print("Left hand fraction:", round(left / total, 3))
    print("Right hand fraction:", round(right / total, 3))
