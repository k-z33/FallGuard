"""Structured JSON log (SIEM friendly, e.g. Wazuh) plus optional webhook with retries."""
import json
import logging
import threading
import time
import urllib.request

log = logging.getLogger("fallguard")


def emit(event: str, **fields):
    log.warning(json.dumps({"app": "fallguard", "event": event, "ts": time.time(), **fields}))


def send_webhook(url: str, payload: dict, attempts: int = 3):
    """Runs in the background so detection never waits on the network. No patient data in payload."""
    if not url:
        return

    def run():
        for n in range(attempts):
            try:
                req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=5).close()
                return
            except Exception as exc:  # network errors must not stop monitoring
                emit("webhook_failed", attempt=n + 1, error=type(exc).__name__)
                time.sleep(2 ** n)

    threading.Thread(target=run, daemon=True).start()
