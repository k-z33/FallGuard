"""Background thread: read frames, detect falls, raise alerts, reconnect on camera loss."""
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from .alerts import emit, send_webhook
from .condition import Condition, HelpGesture, Walking
from .config import Settings
from .detector import FallDetector
from .draw import annotate, annotate_other, posture
from .features import load_classifier
from .gestures import load_pose_model
from .latest import LatestFrame
from .sound import Alarm


class Monitor:
    def __init__(self, cfg: Settings, store, estimator_factory=None, capture_factory=cv2.VideoCapture):
        self.cfg, self.store = cfg, store
        self._factory = estimator_factory
        self._capture = capture_factory
        self._stop = threading.Event()
        self._thread = None
        self.status = {"camera": "starting", "state": "NO_PERSON", "last_frame": 0.0}
        self.jpeg: bytes | None = None
        self.frame_id = 0
        self.privacy = cfg.privacy_mode
        self.status.update(posture="NONE", posture_since=time.time(), fps=0.0)
        self._ticks = deque(maxlen=30)
        self._labels = deque(maxlen=8)
        self._eye_reader, self._eyes_raw = None, "UNKNOWN"
        self.help, self.walking = HelpGesture(), Walking()
        self._log = deque(maxlen=8)
        self._last_summary = ""
        self._pose_model = load_pose_model(cfg.pose_model_path)
        self._counts = deque(maxlen=15)
        self.condition = Condition(cfg.check_seconds)
        self.status.update(eyes="UNKNOWN", still=0, awareness="UNKNOWN", in_bed=False,
                           people=0, others=[], activity="NONE", help=False, log=[],
                           seconds={"STANDING": 0.0, "SITTING": 0.0, "LYING": 0.0})
        classifier = load_classifier(cfg.fall_model_path)
        self.detector = FallDetector(cfg.drop_speed, cfg.lying_angle, cfg.confirm_seconds, cfg.bed_zone,
                                     classifier, cfg.decider)
        self.alarm = Alarm(store.has_open_alarm, enabled=cfg.sound_alarm)
        emit("detector_ready", decider=self.detector.decider)

    def start(self):
        self._thread = threading.Thread(target=self._guarded, daemon=True)
        self._thread.start()
        self.alarm.start()

    def stop(self):
        self._stop.set()
        self.alarm.stop()
        if self._thread:
            self._thread.join(timeout=5)

    def process(self, frame, pose, now: float, original=None, others=()):
        result = self.detector.update(pose if pose and pose.reliable else None, now)
        if result.new_alert:
            self._raise("FALL", "fall_detected")

        learned = self._pose_model(pose) if pose and self._pose_model else None
        if pose:
            rule = posture(pose, self.cfg.lying_angle)
            self._labels.append(learned.upper() if learned in ("standing", "sitting", "lying") else rule)
        else:
            self._labels.clear()
        label = Counter(self._labels).most_common(1)[0][0] if self._labels else "NONE"
        if self._eye_reader and self.frame_id % 5 == 0:  # every few frames is enough
            self._eyes_raw = self._eye_reader(frame if original is None else original, pose)
        in_bed = bool(pose and pose.reliable and self.detector._in_bed(pose))
        if self.help.update(pose, now, learned == "hand_raised"):
            self._raise("HELP", "help_requested")
        walking = self.walking.update(pose, now)
        cond = self.condition.update(pose, self._eyes_raw, now, hand=self.help.active,
                                     fallen=result.state == "FALL", in_bed=in_bed)
        event = cond.pop("event")
        if event == "ASK":
            self.alarm.say("Are you okay? Please raise your hand.")
        elif event:
            self._raise(event, event.lower())

        activity = label
        if result.state == "FALL":
            activity = "FALL"
        elif self.help.active:
            activity = "HELP"
        elif walking and label == "STANDING":
            activity = "WALKING"
        self._counts.append(len(others) + (1 if pose else 0))
        people = sorted(self._counts)[len(self._counts) // 2]  # ignores one-frame ghosts
        others = list(others) if sum(c > 1 for c in self._counts) > 7 else []
        other_labels = [posture(p, self.cfg.lying_angle) for p in others]
        summary = f"{people} person(s), patient: {activity}, {cond['awareness']}"
        if summary != self._last_summary and (not self._log or time.time() - self._log[0]["ts"] >= 1):
            self._last_summary = summary
            self._log.appendleft({"ts": time.time(), "text": summary})
        self.status.update(people=people, others=other_labels, activity=activity,
                           help=self.help.active, log=list(self._log))

        wall = time.time()
        if label != self.status["posture"]:
            self.status.update(posture=label, posture_since=wall)
        if label in self.status["seconds"] and self._ticks:
            self.status["seconds"][label] += min(wall - self._ticks[-1], 1.0)
        self._ticks.append(wall)
        span = wall - self._ticks[0]
        state = result.state if pose or result.state != "NO_PERSON" else "NO_PERSON"
        self.status.update(state=state, last_frame=wall, in_bed=in_bed, **cond,
                           fps=round((len(self._ticks) - 1) / span, 1) if span > 0 else 0.0)

        view = np.full_like(frame, 235) if self.privacy else frame.copy()
        for number, (other, name) in enumerate(zip(others, other_labels), start=2):
            annotate_other(view, other, name, number)
        annotate(view, pose, result.state, "HELP" if self.help.active else activity, cond["eyes"])
        self.jpeg = cv2.imencode(".jpg", view)[1].tobytes()
        self.frame_id += 1

    def _raise(self, kind: str, log_name: str):
        event_id = self.store.add_event(self.cfg.camera_id, kind)
        payload = {"event_id": event_id, "camera": self.cfg.camera_id, "kind": kind}
        emit(log_name, **payload)
        send_webhook(self.cfg.webhook_url, payload)

    def _guarded(self):
        try:
            self._run()
        except Exception as exc:
            self.status["camera"] = "error"
            emit("monitor_crashed", error=f"{type(exc).__name__}: {exc}")

    def _run(self):
        if self._factory:
            estimator = self._factory()
        else:
            from .pose import PoseEstimator
            estimator = PoseEstimator(self.cfg.model_path)
            if Path(self.cfg.face_model_path).exists():
                from .face import EyeReader
                self._eye_reader = EyeReader(self.cfg.face_model_path)
        src = self.cfg.camera_source
        is_file = not src.isdigit() and "://" not in src
        while not self._stop.is_set():
            cap = self._capture(int(src) if src.isdigit() else src)
            if not cap.isOpened():
                self._lost()
                continue
            self.status["camera"] = "online"
            self.detector.reset()
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            n, started = 0, time.monotonic()
            if not is_file:
                cap = LatestFrame(cap)
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                original = frame
                h, w = frame.shape[:2]
                if w > 640:  # smaller frames = faster detection and smoother video
                    frame = cv2.resize(frame, (640, h * 640 // w), interpolation=cv2.INTER_AREA)
                now = time.monotonic()
                if is_file:  # play files at real speed
                    self._stop.wait(max(0, n / fps - (now - started)))
                    now = time.monotonic()
                pose = estimator(frame, now)
                self.process(frame, pose, now, original, getattr(estimator, "others", []))
            cap.release()
            if is_file:
                self.status["camera"] = "finished"
                return
            self._lost()

    def _lost(self):
        if self.status["camera"] != "offline":
            self.status["camera"] = "offline"
            self.store.add_event(self.cfg.camera_id, "CAMERA_OFFLINE")
            emit("camera_offline", camera=self.cfg.camera_id)
            send_webhook(self.cfg.webhook_url, {"camera": self.cfg.camera_id, "kind": "CAMERA_OFFLINE"})
        self._stop.wait(3)
