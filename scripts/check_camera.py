"""Opens a preview window. First run makes macOS ask for camera permission. Press q to close."""
import sys

import cv2

cap = cv2.VideoCapture(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
if not cap.isOpened():
    raise SystemExit("No camera. System Settings > Privacy & Security > Camera: allow Terminal, then reopen Terminal.")
while True:
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Camera opened but no frames. Close other camera apps.")
    cv2.imshow("camera check: keep your whole body visible, q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
