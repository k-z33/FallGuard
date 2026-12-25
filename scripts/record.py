"""Record your own training clips from the Mac camera.

python -m scripts.record normal --count 20
python -m scripts.record fall --count 15     (mattress only, with a helper)
"""
import argparse
import time
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label", choices=["fall", "normal"])
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    out = Path("mydata", args.label)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Camera not available. Run: python -m scripts.check_camera")
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    done = 0
    while done < args.count:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Camera stopped sending frames")
        cv2.putText(frame, f"{args.label} {done + 1}/{args.count}: SPACE=record q=quit", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("record", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key != ord(" "):
            continue
        end = time.time() + 3
        while time.time() < end:  # countdown
            ok, frame = cap.read()
            cv2.putText(frame, str(int(end - time.time()) + 1), (300, 240), 0, 4, (0, 165, 255), 6)
            cv2.imshow("record", frame)
            cv2.waitKey(1)
        frames, start = [], time.time()
        while time.time() - start < args.seconds:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
            cv2.imshow("record", frame)
            cv2.waitKey(1)
        fps = len(frames) / (time.time() - start)
        path = out / f"{int(time.time())}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        for f in frames:
            writer.write(f)
        writer.release()
        print("saved", path)
        done += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
