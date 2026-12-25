"""FastAPI service: dashboard, events API, live view, health check."""
import asyncio
import csv
import io
import logging
import secrets
import time
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from .alerts import emit
from .camera import Monitor
from .config import Settings
from .store import Store


def create_app(cfg: Settings | None = None, start_monitor: bool = True) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = cfg or Settings()
    if len(cfg.password) < 12:
        raise RuntimeError("Set DASH_PASSWORD (at least 12 characters).")
    store = Store(cfg.db_path)
    monitor = Monitor(cfg, store)
    basic = HTTPBasic()
    failures: list[float] = []

    def user(c: HTTPBasicCredentials = Depends(basic)) -> str:
        now = time.time()
        failures[:] = [t for t in failures if now - t < 60]
        if len(failures) >= 10:
            raise HTTPException(429, "Too many failed logins, wait a minute")
        ok_user = secrets.compare_digest(c.username.encode(), cfg.user.encode())
        ok_pass = secrets.compare_digest(c.password.encode(), cfg.password.encode())
        if not (ok_user and ok_pass):
            failures.append(now)
            emit("login_failed")
            raise HTTPException(401, "Unauthorized", headers={"WWW-Authenticate": "Basic"})
        return c.username

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if start_monitor:
            monitor.start()
        yield
        monitor.stop()

    app = FastAPI(title="FallGuard", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.monitor, app.state.store = monitor, store

    @app.get("/health")
    def health():
        s = monitor.status
        ok = s["camera"] == "online" and time.time() - s["last_frame"] < 10
        return JSONResponse({"ok": ok, "camera": s["camera"]}, status_code=200 if ok else 503)

    @app.get("/")
    def index(_: str = Depends(user)):
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/api/status")
    def status(_: str = Depends(user)):
        return monitor.status

    @app.get("/api/events")
    def events(_: str = Depends(user)):
        return store.events()

    @app.post("/api/events/{event_id}/ack")
    def ack(event_id: int, who: str = Depends(user), x_requested_with: str = Header("")):
        if x_requested_with != "fallguard":  # blocks cross-site form posts
            raise HTTPException(403, "Missing header")
        if not store.acknowledge(event_id, who):
            raise HTTPException(404, "No open event with that id")
        return {"ok": True}

    @app.get("/api/stats")
    def stats(_: str = Depends(user)):
        today = date.today()
        days = [today - timedelta(days=n) for n in range(6, -1, -1)]
        falls = [date.fromtimestamp(t) for t in store.fall_times(time.mktime(days[0].timetuple()))]
        return {"privacy": monitor.privacy,
                "days": [{"day": d.strftime("%a"), "falls": falls.count(d)} for d in days]}

    @app.post("/api/privacy")
    def privacy(on: bool, who: str = Depends(user), x_requested_with: str = Header("")):
        if x_requested_with != "fallguard":
            raise HTTPException(403, "Missing header")
        monitor.privacy = on
        store.audit(who, f"privacy {'on' if on else 'off'}")
        return {"privacy": on}

    @app.get("/api/report.csv")
    def report(who: str = Depends(user)):
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["id", "time", "camera", "event", "acknowledged_by", "response_seconds"])
        for e in store.events(1000):
            w.writerow([e["id"], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["ts"])), e["camera"],
                        e["kind"], e["ack_by"] or "", round(e["ack_ts"] - e["ts"]) if e["ack_ts"] else ""])
        store.audit(who, "export report")
        return Response(out.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=fallguard-report.csv"})

    @app.get("/stream")
    def stream(_: str = Depends(user)):
        async def frames():
            last = -1
            while True:
                if monitor.frame_id != last and monitor.jpeg is not None:
                    last = monitor.frame_id
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + monitor.jpeg + b"\r\n"
                await asyncio.sleep(0.03)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/frame.jpg")
    async def frame(_: str = Depends(user)):
        await asyncio.sleep(0)
        if monitor.jpeg is None:
            raise HTTPException(503, "No frame yet")
        return Response(monitor.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    return app
