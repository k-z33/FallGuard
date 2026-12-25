"""Record YOUR postures and gestures for training. Stop the server first.

python -m scripts.collect            (3 rounds of standing, sitting, lying, hand_raised)
Only body point numbers are saved, no video.
"""
import time
from pathlib import Path

import cv2
import numpy as np

from app.config import Settings
from app.gestures import CLASSES, pose_features
from app.pose import PoseEstimator

SECONDS, ROUNDS = 20, 3
TIPS = {"standing": "walk and turn slowly, arms down", "sitting": "chair and bed edge, turn sideways",
        "lying": "back, left, right, face down", "hand_raised": "left, right, both; standing, sitting, lying"}


def main():
    cfg = Settings()
    out = Path("mydata/poses")
    out.mkdir(parents=True, exist_ok=True)
    cap, est = cv2.VideoCapture(0), PoseEstimator(cfg.model_path)
    if not cap.isOpened():
        raise SystemExit("Camera not available. Stop the server and run scripts.check_camera")

    def show(text):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Camera stopped")
        frame = cv2.resize(frame, (640, frame.shape[0] * 640 // frame.shape[1]))
        pose = est(frame, time.monotonic())
        view = frame.copy()
        if pose:
            for x, y in pose.points.values():
                cv2.circle(view, (int(x), int(y)), 4, (0, 255, 0), -1)
        cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("collect", view)
        return pose, cv2.waitKey(1) & 0xFF

    for round_no in range(1, ROUNDS + 1):
        for label in CLASSES:
            while True:
                _, key = show(f"{round_no}/{ROUNDS} {label.upper()}: SPACE=start q=quit")
                if key == ord("q"):
                    return
                if key == ord(" "):
                    break
            end = time.time() + 8  # time to get into position
            while time.time() < end:
                show(f"get ready: {label} ({int(end - time.time()) + 1})")
            rows, end = [], time.time() + SECONDS
            while time.time() < end:
                pose, _ = show(f"RECORDING {label}: {TIPS[label]}")
                if pose:
                    rows.append(pose_features(pose))
            if len(rows) < 30:
                print(f"{label}: person was hardly visible, this take is not saved")
                continue
            np.save(out / f"{label}__{int(time.time())}.npy", np.array(rows))
            print(f"saved {label}: {len(rows)} frames")
    cap.release()
    cv2.destroyAllWindows()
    print("Now run: python -m scripts.train_posture")


if __name__ == "__main__":
    main()
