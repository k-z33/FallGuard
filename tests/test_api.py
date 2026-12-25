import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.detector import Pose
from app.main import create_app

AUTH = ("nurse", "test-password-123")


@pytest.fixture
def app(tmp_path):
    cfg = Settings(db_path=str(tmp_path / "t.db"), password=AUTH[1], user=AUTH[0], webhook_url="")
    return create_app(cfg, start_monitor=False)


def test_weak_password_refused(tmp_path):
    with pytest.raises(RuntimeError):
        create_app(Settings(db_path=str(tmp_path / "t.db"), password="123"), start_monitor=False)


def test_auth_required_and_health_reports_down(app):
    c = TestClient(app)
    for path in ("/", "/api/events", "/api/status", "/frame.jpg"):
        assert c.get(path).status_code == 401
    assert c.get("/health").status_code == 503


def test_fall_to_acknowledge_flow(app):
    monitor, frame = app.state.monitor, np.zeros((480, 640, 3), np.uint8)
    stand = Pose((320, 150), (320, 270), 640, 480)
    lying = Pose((200, 430), (320, 440), 640, 480)
    t = 0.0
    for pose in [stand] * 20 + [lying] * 100:
        monitor.process(frame, pose, t)
        t += 0.05
    c = TestClient(app)
    events = c.get("/api/events", auth=AUTH).json()
    assert [e["kind"] for e in events] == ["FALL"]
    url = f"/api/events/{events[0]['id']}/ack"
    assert c.post(url, auth=AUTH).status_code == 403
    headers = {"X-Requested-With": "fallguard"}
    assert c.post(url, auth=AUTH, headers=headers).status_code == 200
    assert c.post(url, auth=AUTH, headers=headers).status_code == 404
    assert c.get("/frame.jpg", auth=AUTH).headers["content-type"] == "image/jpeg"


def test_login_rate_limit(app):
    c = TestClient(app)
    for _ in range(10):
        c.get("/api/events", auth=("nurse", "wrong"))
    assert c.get("/api/events", auth=AUTH).status_code == 429


def test_privacy_switch_stats_and_report(app):
    c = TestClient(app)
    assert c.post("/api/privacy?on=false", auth=AUTH).status_code == 403
    assert c.post("/api/privacy?on=false", auth=AUTH, headers={"X-Requested-With": "fallguard"}).status_code == 200
    app.state.store.add_event("room-1", "FALL")
    stats = c.get("/api/stats", auth=AUTH).json()
    assert stats["privacy"] is False and stats["days"][-1]["falls"] == 1
    assert "FALL" in c.get("/api/report.csv", auth=AUTH).text
    assert c.get("/api/report.csv").status_code == 401


def test_raised_hand_and_visitor_show_in_live_activity(app):
    monitor, frame = app.state.monitor, np.zeros((480, 640, 3), np.uint8)
    pose = Pose((320, 200), (320, 320), 640, 480, points={11: (290, 200), 12: (350, 200), 15: (280, 100)})
    visitor = Pose((500, 150), (500, 270), 640, 480, points={11: (480, 150), 24: (520, 270)})
    for i in range(40):
        monitor.process(frame, pose, i / 10, others=[visitor])
    status = TestClient(app).get("/api/status", auth=AUTH).json()
    assert status["people"] == 2 and status["help"] is True and status["activity"] == "HELP"
    assert [e["kind"] for e in app.state.store.events()] == ["HELP"]
    assert app.state.store.has_open_alarm()
