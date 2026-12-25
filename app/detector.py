"""Rule-based fall detection on pose keypoints. No camera or ML library needed here."""
import math
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Pose:
    """Mid-shoulder and mid-hip in pixels (y grows downwards)."""
    shoulder: tuple[float, float]
    hip: tuple[float, float]
    frame_w: int
    frame_h: int
    aspect: float = 0.0  # body box width / height
    points: dict = field(default_factory=dict)  # visible landmarks: index -> (x, y)
    reliable: bool = True  # False when the hips are hidden


@dataclass
class Result:
    state: str          # NO_PERSON | NORMAL | SUSPECTED | FALL
    new_alert: bool = False
    angle: float = 0.0  # torso angle from vertical, degrees
    speed: float = 0.0  # hip drop speed, torso-lengths per second


class FallDetector:
    """A fall = fast downward hip movement, then a lying posture that lasts.

    Slowly lying down does not alert. Positions inside bed_zone are ignored.
    """

    WINDOW = 0.5        # seconds used to measure drop speed
    DROP_MEMORY = 1.5   # a drop must be followed by lying within this time

    def __init__(self, drop_speed=1.2, lying_angle=55.0, confirm_seconds=3.0, bed_zone=None,
                 classifier=None, decider="either"):
        self.drop_speed = drop_speed
        self.lying_angle = lying_angle
        self.confirm_seconds = confirm_seconds
        self.bed_zone = bed_zone  # (x1, y1, x2, y2) as fractions of the frame
        self.classifier = classifier  # optional trained model, see features.py
        self.decider = decider if classifier else "rules"  # rules | ml | either
        self.reset()

    def reset(self):
        self._history = deque()          # (time, hip_y)
        self._torso = deque(maxlen=60)   # upright torso lengths
        self._last_drop = None
        self._suspect_since = None
        self._alerted = False
        if self.classifier:
            self.classifier.reset()

    def _in_bed(self, pose: Pose) -> bool:
        if not self.bed_zone:
            return False
        x1, y1, x2, y2 = self.bed_zone
        x, y = pose.hip[0] / pose.frame_w, pose.hip[1] / pose.frame_h
        return x1 <= x <= x2 and y1 <= y <= y2

    def _confirm(self, now: float, angle=0.0, speed=0.0) -> Result:
        if now - self._suspect_since >= self.confirm_seconds:
            new = not self._alerted
            self._alerted = True
            return Result("FALL", new, angle, speed)
        return Result("SUSPECTED", False, angle, speed)

    def update(self, pose: Pose | None, now: float) -> Result:
        if self.classifier and self.classifier.update(pose, now) and self.decider != "rules":
            self._last_drop = now
        if pose is None:
            # Person vanished right after a fall or drop: do not forget it.
            if self._suspect_since is None and self._last_drop is not None \
                    and now - self._last_drop <= self.DROP_MEMORY:
                self._suspect_since = now
            if self._suspect_since is not None:
                return self._confirm(now)
            return Result("NO_PERSON")

        dx = pose.shoulder[0] - pose.hip[0]
        dy = pose.hip[1] - pose.shoulder[1]
        length = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(abs(dx), dy))
        lying = angle >= self.lying_angle

        if not lying and length > 0:
            self._torso.append(length)
        torso = sorted(self._torso)[len(self._torso) // 2] if self._torso else max(length, 1.0)

        self._history.append((now, pose.hip[1]))
        while now - self._history[0][0] > self.WINDOW:
            self._history.popleft()
        t0, y0 = self._history[0]
        speed = (pose.hip[1] - y0) / torso / (now - t0) if now - t0 >= 0.1 else 0.0

        if self._in_bed(pose):
            self._last_drop = self._suspect_since = None
            self._alerted = False
            return Result("NORMAL", False, angle, speed)

        if speed >= self.drop_speed and self.decider != "ml":
            self._last_drop = now

        if not lying:
            # Upright again (or never lay down): clear any suspicion.
            self._suspect_since = None
            self._alerted = False
            return Result("NORMAL", False, angle, speed)

        if self._suspect_since is None:
            if self._last_drop is None or now - self._last_drop > self.DROP_MEMORY:
                return Result("NORMAL", False, angle, speed)
            self._suspect_since = now
        return self._confirm(now, angle, speed)
