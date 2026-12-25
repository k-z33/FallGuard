"""Eyes, movement, help gesture and walking over time.

This is NOT a medical consciousness test: sleep and unconsciousness look the same on camera.
So the system asks the person to respond, and alerts a human when nobody does.
"""
import math
from collections import Counter, deque

ANSWER_SECONDS = 15


def hand_raised(pose) -> bool:
    """A wrist above the shoulder line (or above the nose)."""
    shoulders = [pose.points[i] for i in (11, 12) if i in pose.points]
    width = math.dist(*shoulders) if len(shoulders) == 2 else 0
    size = max(math.dist(pose.shoulder, pose.hip), width, 1.0)
    lying = abs(pose.hip[0] - pose.shoulder[0]) > abs(pose.hip[1] - pose.shoulder[1])
    limit = pose.shoulder[1] - (0.5 if lying else 0.15) * size
    if not lying and 0 in pose.points:  # nose
        limit = max(limit, pose.points[0][1])
    return any(i in pose.points and pose.points[i][1] < limit for i in (15, 16))


class HelpGesture:
    """A hand held up for `hold` seconds asks for help, once per raise."""

    def __init__(self, hold: float = 0.8, rearm: float = 3.0):
        self.hold, self.rearm = hold, rearm
        self._since = self._last_up = None
        self.active = False

    def update(self, pose, now: float, seen_by_model=False) -> bool:
        if pose is not None and (seen_by_model or hand_raised(pose)):
            self._since = now if self._since is None else self._since
            self._last_up = now
            if not self.active and now - self._since >= self.hold:
                self.active = True
                return True
        else:
            if self._last_up is None or now - self._last_up > 0.4:
                self._since = None
            if self.active and now - self._last_up >= self.rearm:
                self.active = False
        return False


class Walking:
    def __init__(self):
        self._history = deque()

    def update(self, pose, now: float) -> bool:
        if pose is None:
            self._history.clear()
            return False
        self._history.append((now, pose.hip[0]))
        while now - self._history[0][0] > 1.5:
            self._history.popleft()
        torso = max(math.dist(pose.shoulder, pose.hip), 1.0)
        return abs(pose.hip[0] - self._history[0][1]) > 0.6 * torso


class Condition:
    def __init__(self, check_seconds: float = 30):
        self.check_seconds = check_seconds
        self.reset()

    def reset(self):
        self._eyes = deque(maxlen=8)
        self._anchor = None  # (shoulder, hip) where the person last moved
        self._moved_at = None
        self._closed_since = self._asked_at = None
        self._reported = False

    def update(self, pose, eyes: str, now: float, hand=False, fallen=False, in_bed=False) -> dict:
        """event is None, ASK, NO_RESPONSE or CHECK_PATIENT."""
        if pose is None:
            self.reset()
            return {"eyes": "UNKNOWN", "still": 0, "awareness": "UNKNOWN", "event": None}
        self._eyes.append(eyes)
        eyes = Counter(self._eyes).most_common(1)[0][0]  # ignores normal blinking
        torso = max(math.dist(pose.shoulder, pose.hip), 1.0)
        points = (pose.shoulder, pose.hip)
        if self._anchor is None or max(map(math.dist, points, self._anchor)) > 0.12 * torso:
            self._anchor, self._moved_at = points, now
        if eyes == "OPEN":
            self._closed_since = None
        elif eyes == "CLOSED" and self._closed_since is None:
            self._closed_since = now
        still = now - self._moved_at
        closed = now - self._closed_since if self._closed_since is not None else 0
        silent = min(still, closed) >= self.check_seconds or (fallen and still >= self.check_seconds)

        event = None
        awareness = {"OPEN": "AWAKE", "CLOSED": "EYES CLOSED"}.get(eyes, "UNKNOWN")
        if not silent or hand:
            self._asked_at, self._reported = None, False
        elif in_bed and not fallen:  # probably asleep: do not wake, ask staff to look
            if not self._reported:
                self._reported, event = True, "CHECK_PATIENT"
            awareness = "ASLEEP OR UNRESPONSIVE"
        else:
            if self._asked_at is None:
                self._asked_at, event = now, "ASK"
            elif now - self._asked_at >= ANSWER_SECONDS and not self._reported:
                self._reported, event = True, "NO_RESPONSE"
            awareness = "NO RESPONSE" if self._reported else "CHECKING RESPONSE"
        return {"eyes": eyes, "still": int(still), "awareness": awareness, "event": event}
