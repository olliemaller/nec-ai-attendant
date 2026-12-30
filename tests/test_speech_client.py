"""The attendant's side of the speech socket: what it asks for, and what it does when nothing answers."""
from __future__ import annotations

import asyncio
import json
import socketserver
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import httpx
import numpy as np
import pytest

import attendant as at


@pytest.fixture
def speech():
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def answer(self, status, body, rate=None):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if rate:
                self.send_header("X-Sample-Rate", str(rate))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.answer(200, json.dumps({"voices": ["af_heart", "bf_emma"], "files": {"kokoro_model": "/m"},
                                         "pronunciation": "misaki"}).encode())

        def do_POST(self):
            asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if asked[-1]["text"] == "bad":
                return self.answer(500, b"")
            tone = np.sin(np.arange(24000) * 2 * np.pi * 440 / 24000).astype("<f4")
            self.answer(200, tone.tobytes(), 24000)

        def log_message(self, *args):
            pass

        def address_string(self):
            return "test"

    with tempfile.TemporaryDirectory(dir="/tmp") as d:  # a socket's path must be short
        with socketserver.ThreadingUnixStreamServer(f"{d}/s", Handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            cfg = at.load_config(None)
            cfg["speech_socket"], cfg["pronunciations"] = f"{d}/s", {"Siobhan": "x"}
            yield cfg, asked
            server.shutdown()


def test_a_sentence_comes_back_as_phone_audio(speech):
    cfg, asked = speech
    tts = at.Tts(cfg)
    assert tts.voices() == {"af_heart", "bf_emma"}
    pcm = asyncio.run(tts.synth("Hello."))
    assert asked == [{"text": "Hello.", "voice": "af_heart", "speed": 0.95, "pronunciations": {"Siobhan": "x"}}]
    samples = np.frombuffer(pcm, "<i2")
    assert len(samples) == at.RATE + at.RATE * cfg["tts_gap_ms"] // 1000  # one second, then the gap
    assert abs(int(samples.max()) - cfg["tts_peak"] * 32767) < 50
    asyncio.run(tts.synth("Hello."))
    assert len(asked) == 1  # from the cache
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(tts.synth("bad"))


def test_no_speech_program_is_an_error_in_the_log_not_a_crash(tmp_path, caplog):
    cfg = at.load_config(None)
    cfg["speech_socket"] = str(tmp_path / "none")
    tts = at.Tts(cfg, wait_s=0)
    assert tts.voices() is None and "can't speak" in caplog.text


def test_check_config_refuses_without_the_speech_program(tmp_path, monkeypatch):
    conf = tmp_path / "c.json"
    conf.write_text(json.dumps({"speech_socket": str(tmp_path / "s")}))
    monkeypatch.setattr(sys, "argv", ["attendant.py", "--config", str(conf), "--check-config"])
    with pytest.raises(SystemExit) as stop:
        at.main()
    assert stop.value.code == 2
    Path(tmp_path / "s").touch()
    at.main()
