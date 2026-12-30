# Copyright (C) 2026 Oliver Maller
# SPDX-License-Identifier: GPL-3.0-or-later
"""The speech program's socket, with a fake voice."""
import http.client
import json
import os
import socket
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import speech_server as ss  # noqa: E402


class Voice:
    def info(self):
        return {"voices": ["af_heart"], "files": {}, "pronunciation": "misaki"}

    def speak(self, text, voice, speed, pronunciations):
        if text == "bad":
            raise RuntimeError("private words")
        return f"{text}|{voice}|{speed}|{pronunciations}".encode(), 24000


def ask(path, method, url, body=None, headers={}):
    conn = http.client.HTTPConnection("speech")
    conn.sock = socket.socket(socket.AF_UNIX)
    conn.sock.connect(path)
    conn.request(method, url, body, headers)
    reply = conn.getresponse()
    return reply.status, reply.read(), reply.headers.get("X-Sample-Rate")


def test_socket(caplog):
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        path = f"{d}/s"
        Path(path).write_text("left behind")
        with ss.Server(path, Voice()) as server:
            assert os.stat(path).st_mode & 0o777 == 0o600
            threading.Thread(target=server.serve_forever, daemon=True).start()
            assert json.loads(ask(path, "GET", "/info")[1])["voices"] == ["af_heart"]
            good = json.dumps({"text": "Hi", "voice": "af_heart", "speed": 0.9})
            assert ask(path, "POST", "/speak", good) == (200, b"Hi|af_heart|0.9|{}", "24000")
            too_long = {"Content-Length": str(ss.MAX_BODY + 1)}
            assert ask(path, "POST", "/speak", good, too_long)[0] == 400
            for bad in ("", "nope", "[]", '{"text": "Hi"}'):
                assert ask(path, "POST", "/speak", bad)[0] == 400
            assert ask(path, "GET", "/speak")[0] == ask(path, "POST", "/other", "{}")[0] == 404
            assert ask(path, "POST", "/speak", '{"text": "bad", "voice": "x"}')[:2] == (500, b"RuntimeError")
            assert "private" not in caplog.text
            server.shutdown()
