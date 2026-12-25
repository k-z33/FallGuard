"""Repeats an alarm sound on the computer until every fall is acknowledged."""
import shutil
import subprocess
import threading

SOUND = "/System/Library/Sounds/Sosumi.aiff"  # ships with macOS


class Alarm:
    def __init__(self, is_open, enabled=True, every=3.0):
        self._is_open, self._every = is_open, every
        self._player = shutil.which("afplay") if enabled else None
        self._voice = shutil.which("say") if enabled else None
        self._stop = threading.Event()

    def say(self, text: str):
        if self._voice:
            subprocess.Popen([self._voice, text])

    def start(self):
        if self._player:
            threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(self._every):
            if self._is_open():
                subprocess.run([self._player, SOUND], check=False, timeout=10)
