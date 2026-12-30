#!/usr/bin/env python3
# Copyright (C) 2026 Oliver Maller
# SPDX-License-Identifier: GPL-3.0-or-later
"""Kokoro text to speech over HTTP on a local Unix socket. Text in, sound out: it knows nothing about calls.

  GET  /info   {"voices": [...], "files": {name: path}, "pronunciation": "misaki" or "eSpeak"}
  POST /speak  {"text", "voice", "speed", "pronunciations": {word: phonemes}}
               -> mono 32-bit float samples (little-endian), with their rate in the X-Sample-Rate header

A separate program under the GPL (see LICENSE in this folder), because the phonemizer and eSpeak NG it loads are GPL.
Any program can use it; it doesn't import, and isn't imported by, anything else in this repository.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import socketserver
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

# Nothing may download or phone home while it runs. Set before the model libraries are imported (lazily, below).
for _key, _value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                     "DO_NOT_TRACK": "1"}.items():
    os.environ.setdefault(_key, _value)

LOG = logging.getLogger("speech")
MAX_BODY = 64 * 1024
DEFAULTS = {
    "kokoro_model": "/opt/nec-ai-attendant/voices/kokoro-v1.0.onnx",
    "kokoro_voices": "/opt/nec-ai-attendant/voices/voices-v1.0.bin",
    "kokoro_lang": "en-us",
    "kokoro_g2p": "misaki",
    "tts_threads": 6,
}


class Speaker:
    def __init__(self, cfg: dict[str, Any]) -> None:
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        self.lang = cfg["kokoro_lang"]
        self.lock = threading.Lock()
        self.files = {"kokoro_model": str(cfg["kokoro_model"]), "kokoro_voices": str(cfg["kokoro_voices"])}
        # A few threads and no busy-spinning, so speaking never starves a language model on the same CPUs.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(cfg["tts_threads"])
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        session = ort.InferenceSession(cfg["kokoro_model"], opts, providers=["CPUExecutionProvider"])
        self.kokoro = Kokoro.from_session(session, cfg["kokoro_voices"])
        self.g2p = None
        if cfg["kokoro_g2p"] == "misaki":
            try:  # Kokoro's own pronunciation engine: much more natural than plain eSpeak
                import spacy.util

                # misaki downloads its spaCy model when it's missing: never while running.
                if not spacy.util.is_package("en_core_web_sm"):
                    raise RuntimeError("the spaCy model en_core_web_sm isn't installed (it is never downloaded "
                                       "while running; see requirements.txt)")
                from misaki import en, espeak

                british = self.lang == "en-gb"
                self.g2p = en.G2P(trf=False, british=british, fallback=espeak.EspeakFallback(british=british))
                self.files["spacy"] = str(spacy.util.get_package_path("en_core_web_sm"))
            except Exception as exc:  # noqa: BLE001 - eSpeak pronunciation still works
                LOG.warning("misaki unavailable (%s): using eSpeak pronunciation", exc)
        LOG.info("Kokoro ready (%s, %s pronunciation) on CPU", self.lang, self.info()["pronunciation"])

    def info(self) -> dict[str, Any]:
        return {"voices": sorted(self.kokoro.get_voices()), "files": self.files,
                "pronunciation": "misaki" if self.g2p else "eSpeak"}

    def speak(self, text: str, voice: str, speed: float, pronunciations: dict[str, str]) -> tuple[bytes, int]:
        with self.lock:
            if self.g2p is None:
                samples, rate = self.kokoro.create(text, voice=voice, speed=speed, lang=self.lang)
            else:
                for word, phonemes in pronunciations.items():
                    text = re.sub(rf"\b{re.escape(word)}\b", f"[{word}](/{phonemes}/)", text, flags=re.I)
                phonemes, _ = self.g2p(text)
                samples, rate = self.kokoro.create(phonemes, voice=voice, speed=speed, is_phonemes=True)
        return samples.astype("<f4").tobytes(), int(rate)


class Handler(BaseHTTPRequestHandler):
    server: "Server"

    def reply(self, status: int, body: bytes, **headers: Any) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), str(value))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/info":
            return self.reply(404, b"")
        self.reply(200, json.dumps(self.server.speaker.info()).encode())

    def do_POST(self) -> None:
        if self.path != "/speak":
            return self.reply(404, b"")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                raise ValueError("the request is empty or too long")
            data = json.loads(self.rfile.read(length))
            args = (str(data["text"]), str(data["voice"]), float(data.get("speed", 1.0)),
                    dict(data.get("pronunciations") or {}))
        except (ValueError, KeyError, TypeError) as exc:
            return self.reply(400, f"bad request: {exc}".encode())
        try:
            sound, rate = self.server.speaker.speak(*args)
        except Exception as exc:  # noqa: BLE001 - one bad sentence must not stop the program
            LOG.warning("could not speak: %s", type(exc).__name__)  # never the text: it can be private
            return self.reply(500, type(exc).__name__.encode())
        self.reply(200, sound, X_Sample_Rate=rate)

    def address_string(self) -> str:
        return "local"  # a Unix socket has no client address

    def log_message(self, *args: Any) -> None:
        pass


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path: str, speaker: Speaker) -> None:
        self.speaker = speaker
        Path(path).unlink(missing_ok=True)  # left behind by a crash
        old = os.umask(0o177)  # only this user may connect
        try:
            super().__init__(path, Handler)
        finally:
            os.umask(old)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kokoro text to speech on a local socket")
    parser.add_argument("--config", help="JSON file; only the kokoro_* and tts_threads keys are read")
    parser.add_argument("--socket", default="/run/nec-ai-attendant-speech/speech.sock")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    given = json.loads(Path(args.config).read_text()) if args.config else {}
    speaker = Speaker({key: given.get(key, value) for key, value in DEFAULTS.items()})
    Server(args.socket, speaker).serve_forever()  # the socket appears only once the voice is ready


if __name__ == "__main__":
    main()
