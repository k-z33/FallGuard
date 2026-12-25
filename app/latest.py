"""Reads the camera in its own thread so detection always gets the newest frame (no growing delay)."""
import threading


class LatestFrame:
    def __init__(self, cap):
        self._cap, self._frame, self._ok, self._closed = cap, None, True, False
        self._new = threading.Condition()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._closed:
            ok, frame = self._cap.read()
            with self._new:
                self._ok, self._frame = ok, frame
                self._new.notify()
            if not ok:
                return

    def read(self, timeout: float = 5.0):
        with self._new:
            if not self._new.wait_for(lambda: self._frame is not None or not self._ok, timeout):
                return False, None
            frame, self._frame = self._frame, None  # hand out each frame once
            return self._ok, frame

    def release(self):
        self._closed = True
        self._thread.join(timeout=2)
        self._cap.release()
