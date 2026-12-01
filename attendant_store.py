#!/usr/bin/env python3
"""Call log (SQLite) and HTTP API for the NEC AI attendant engine.

The engine is the only thing that touches the database. The dashboard, Home Assistant and anything else use
the HTTP API below (see CONTRACT.md), with a bearer token:

    GET  /api/status                     GET  /api/calls?limit=50&before=<id>
    GET  /api/calls/{id}                 GET  /api/calls/{id}/recording
    GET  /api/messages?status=new|done|all        POST /api/messages/{id} {"status": "done"|"new"}
    GET/PUT /api/lists/{allow|block}     GET/PUT /api/settings
    GET  /api/stats?days=30              WS   /api/events

Run on its own against an existing database (handy for the dashboard and for tests):

    python3 attendant_store.py --db attendant.db --recordings ./recordings --token-file api.token
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hmac
import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

LOG = logging.getLogger("attendant.store")
VERSION = "0.3.1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id            TEXT PRIMARY KEY,           -- Asterisk ${UNIQUEID}; also the recording's file name
    started_at    TEXT NOT NULL,              -- ISO 8601, local time with offset
    started_epoch REAL NOT NULL,
    ended_at      TEXT,
    caller        TEXT NOT NULL DEFAULT '',   -- digits and leading + only ('' = withheld)
    caller_name   TEXT NOT NULL DEFAULT '',
    mode          TEXT NOT NULL DEFAULT 'outside' CHECK (mode IN ('outside', 'internal')),
    allowlisted   INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'live' CHECK (status IN ('live', 'done')),
    outcome       TEXT CHECK (outcome IN ('transfer', 'message', 'hangup', 'caller_hung_up', 'fallback')),
    target        TEXT NOT NULL DEFAULT '',   -- extension put through to
    target_name   TEXT NOT NULL DEFAULT '',
    flags         TEXT NOT NULL DEFAULT '[]'  -- JSON list from the safeguards (injection, output_blocked, ...)
);
CREATE INDEX IF NOT EXISTS calls_started ON calls (started_epoch);

CREATE TABLE IF NOT EXISTS turns (
    id             INTEGER PRIMARY KEY,
    call_id        TEXT NOT NULL REFERENCES calls (id) ON DELETE CASCADE,
    t_ms           INTEGER NOT NULL,          -- milliseconds since the call started
    role           TEXT NOT NULL CHECK (role IN ('caller', 'attendant', 'tool', 'system')),
    text           TEXT NOT NULL DEFAULT '',
    stt_ms         INTEGER,                   -- caller turns: speech recognition time
    llm_ms         INTEGER,                   -- attendant turns: whole LLM reply time
    first_words_ms INTEGER,                   -- attendant turns: caller stopped -> first reply audio
    tool           TEXT,                      -- tool turns: name, JSON args, JSON result
    args           TEXT,
    result         TEXT
);
CREATE INDEX IF NOT EXISTS turns_call ON turns (call_id, t_ms);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY,
    call_id         TEXT REFERENCES calls (id) ON DELETE SET NULL,
    created_at      TEXT NOT NULL,
    for_person      TEXT NOT NULL DEFAULT '',
    caller_name     TEXT NOT NULL DEFAULT '',
    caller_number   TEXT NOT NULL DEFAULT '',  -- caller ID of the call
    callback_number TEXT NOT NULL DEFAULT '',  -- the number they asked to be called back on
    message         TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'new' CHECK (status IN ('new', 'done')),
    done_at         TEXT
);
CREATE INDEX IF NOT EXISTS messages_status ON messages (status, created_at);

CREATE TABLE IF NOT EXISTS numbers (
    list     TEXT NOT NULL CHECK (list IN ('allow', 'block')),
    number   TEXT NOT NULL,
    added_at TEXT NOT NULL,
    PRIMARY KEY (list, number)
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL                       -- JSON
);

CREATE TABLE IF NOT EXISTS voiceprints (      -- voice ID: numbers only, never recordings
    person      TEXT PRIMARY KEY,             -- a person's name from the directory
    embedding   TEXT,                         -- JSON list of floats; NULL until enrolled
    model       TEXT NOT NULL DEFAULT '',     -- the embedding model it was made with
    samples     INTEGER NOT NULL DEFAULT 0,
    consistency REAL,                         -- lowest sample-to-voiceprint similarity at enrolment
    enrolled_at TEXT,
    pin_hash    TEXT,                         -- PBKDF2-SHA256; NULL = no PIN
    pin_set_at  TEXT
);

CREATE TABLE IF NOT EXISTS voice_checks (
    id      INTEGER PRIMARY KEY,
    time    TEXT NOT NULL,
    call_id TEXT,
    person  TEXT NOT NULL,
    kind    TEXT NOT NULL CHECK (kind IN ('voice', 'pin', 'enrol')),
    score   REAL,
    passed  INTEGER NOT NULL,
    detail  TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS state (            -- the engine's own notes, e.g. the last update check
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL                       -- JSON
);
"""

# The settings the API may read and change, with the engine config key behind each.
SETTINGS: dict[str, tuple[str, Any]] = {
    "answering_outside": ("answering_outside", bool),
    "voice": ("kokoro_voice", str),
    "barge_rms": ("barge_rms", int),
    "barge_echo_factor": ("barge_echo_factor", float),
    "max_call_seconds": ("max_call_seconds", int),
    "record_calls": ("record_calls", bool),
    # after hours: outside callers can only leave a message (a dotted key is nested in the engine config)
    "after_hours_enabled": ("after_hours.enabled", bool),
    "after_hours_start": ("after_hours.start", "time"),
    "after_hours_end": ("after_hours.end", "time"),
    # ---- phones and people ----
    "household": ("household", "text:80"),
    "home_name": ("home_name", "text0:40"),
    "directory": ("directory", "directory"),
    "operator_ext": ("operator_ext", "ext0"),
    "internal_requires_directory": ("internal_requires_directory", bool),
    "greeting": ("greeting", "text:300"),
    "after_hours_greeting": ("after_hours_greeting", "text:300"),
    "recording_notice": ("recording_notice", "text:120"),
    "pronunciations": ("pronunciations", "pronunciations"),
    # ---- other homes (tokens go through PUT /api/v1/homes/{key}/token, never here) ----
    "other_homes": ("other_homes", "homes"),
    # ---- voice ID and security ----
    "voice_threshold": ("voice_threshold", float),
    "voice_max_fails": ("voice_max_fails", int),
    "voice_enrol_minutes": ("voice_enrol_minutes", int),
    "voice_enrol_dial": ("voice_enrol_dial", "dial"),
    # ---- AI and speech ----
    "llm_url": ("llm_url", "url"),
    "llm_model": ("llm_model", "text:80"),
    "llm_slot": ("llm_slot", int),
    "whisper_model": ("whisper_model", "whisper"),
    "tts_speed": ("tts_speed", float),
    "retention_days": ("retention_days", int),
}
# Settings that only take effect after the engine restarts (the dashboard offers a restart).
RESTART_SETTINGS = {"whisper_model"}
WHISPER_MODELS = ("large-v3-turbo", "large-v3", "distil-large-v3", "medium.en", "small.en")
# The same ranges the dashboard's settings form allows.
LIMITS = {"barge_rms": (0, 32767), "barge_echo_factor": (0.0, 10.0), "max_call_seconds": (30, 3600),
          "voice_threshold": (0.2, 0.95), "voice_max_fails": (1, 10), "voice_enrol_minutes": (1, 15),
          "llm_slot": (-1, 15), "tts_speed": (0.7, 1.3), "retention_days": (7, 3650)}
EXT_RE = re.compile(r"\d{2,6}")
CONTROL = re.compile(r"[\x00-\x1f\x7f]")


HOME_STAGES = {"answered", "transfer", "message", "emergency", "ended"}


def other_home_problems(homes: Any) -> list[str]:
    if not isinstance(homes, list):
        return ["other_homes must be a list"]
    problems, keys = [], set()
    for i, home in enumerate(homes):
        where = f"other_homes[{i}]"
        if not isinstance(home, dict):
            problems.append(f"{where} must be an object")
            continue
        key = str(home.get("key", ""))
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", key) or key == "here":
            problems.append(f"{where}.key must be a short lower-case name such as beach_house (not here)")
        elif key in keys:
            problems.append(f"{where}.key {key!r} is used twice")
        keys.add(key)
        if not str(home.get("name", "")).strip():
            problems.append(f"{where}.name is missing")
        if not re.fullmatch(r"https?://[^\s/]+(/\S*)?", str(home.get("ha_url", ""))):
            problems.append(f"{where}.ha_url must be an http(s) address")
        if not str(home.get("ha_token_file", "")).startswith("/"):
            problems.append(f"{where}.ha_token_file must be a full path")
        script = home.get("announce_script", "")
        if script and not re.fullmatch(r"script\.[a-z0-9_]+", str(script)):
            problems.append(f"{where}.announce_script must be a script entity such as script.phone_attendant_announce")
        stages = home.get("announce_stages", ["transfer", "message"])
        if not isinstance(stages, list) or not set(map(str, stages)) <= HOME_STAGES:
            problems.append(f"{where}.announce_stages must list stages from {', '.join(sorted(HOME_STAGES))}")
    return problems


def _text(key: str, value: Any, most: int, empty_ok: bool) -> str:
    if not isinstance(value, str) or CONTROL.search(value) or len(value.strip()) > most \
            or (not empty_ok and not value.strip()):
        raise ValueError(f"{key} must be text of {'up to' if empty_ok else '1 to'} {most} characters")
    return value.strip()


def _check_kind(key: str, kind: Any, value: Any) -> Any:
    """One setting's value, checked and cleaned; raises ValueError with a sentence a person can act on."""
    if isinstance(kind, str) and kind.startswith(("text:", "text0:")):
        return _text(key, value, int(kind.split(":")[1]), kind.startswith("text0"))
    if kind == "directory":
        if not isinstance(value, dict) or len(value) > 100:
            raise ValueError("directory must be up to 100 extensions, each with a name")
        out = {}
        for ext, name in value.items():
            if not EXT_RE.fullmatch(str(ext)):
                raise ValueError(f"extension {ext!r} must be 2 to 6 digits")
            out[str(ext)] = _text(f"the name for {ext}", name, 40, False)
        return dict(sorted(out.items()))
    if kind == "ext0":
        if not isinstance(value, str) or not (value == "" or EXT_RE.fullmatch(value)):
            raise ValueError(f"{key} must be an extension (2 to 6 digits) or empty")
        return value
    if kind == "pronunciations":
        if not isinstance(value, dict) or len(value) > 50:
            raise ValueError("pronunciations must be up to 50 words, each with its sounds")
        out = {}
        for word, sounds in value.items():
            if not re.fullmatch(r"[A-Za-z][A-Za-z'-]{0,39}", str(word)):
                raise ValueError(f"{word!r} must be a single word")
            out[str(word)] = _text(f"the sounds for {word}", sounds, 60, False)
        return out
    if kind == "homes":
        if isinstance(value, list):
            value = [{k: v for k, v in h.items() if k != "token"} if isinstance(h, dict) else h for h in value]
            for h in value:
                if isinstance(h, dict) and h.get("key") and not h.get("ha_token_file"):
                    h["ha_token_file"] = f"{HOME_TOKENS}/{h['key']}.token"
        problems = other_home_problems(value)
        if problems:
            raise ValueError("; ".join(problems))
        return value
    if kind == "dial":
        if not isinstance(value, str) or not re.fullmatch(r"[0-9#* ]{1,20}", value.strip()):
            raise ValueError(f"{key} must be what a house phone dials: digits, * and # (up to 20)")
        return value.strip()
    if kind == "url":
        if not isinstance(value, str) or not re.fullmatch(r"https?://[^\s/]+(/\S*)?", value.strip()):
            raise ValueError(f"{key} must be an http(s) address")
        return value.strip()
    if kind == "whisper":
        if value not in WHISPER_MODELS:
            raise ValueError(f"{key} must be one of: {', '.join(WHISPER_MODELS)}")
        return value
    raise ValueError(f"{key}: unknown kind")


HOME_TOKENS = "/var/lib/nec-ai-attendant/homes"  # tokens set from the dashboard (mode 600, engine user only)
CALL_ID = re.compile(r"[0-9A-Za-z][0-9A-Za-z._-]{0,63}")


def clean_number(raw: Any) -> str:
    raw = str(raw or "").strip()
    digits = re.sub(r"\D", "", raw)
    return (("+" if raw.startswith("+") else "") + digits[:15]) if digits else ""


def check_settings(changes: dict[str, Any]) -> dict[str, Any]:
    """Validated, typed settings from an API body; raises ValueError for anything unknown or out of range."""
    out: dict[str, Any] = {}
    for key, value in changes.items():
        if key not in SETTINGS:
            raise ValueError(f"unknown setting {key!r}")
        kind = SETTINGS[key][1]
        if isinstance(kind, str) and kind not in ("time",):
            out[key] = _check_kind(key, kind, value)
            continue
        if kind is bool:
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
        elif kind == "time":
            if not isinstance(value, str) or not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", value):
                raise ValueError(f"{key} must be a time such as 22:00")
        elif kind is str:
            if not isinstance(value, str) or not re.fullmatch(r"[a-z]{2}_[a-z0-9]{1,20}", value):
                raise ValueError(f"{key} must be a voice name such as af_heart")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a number")
            value = kind(value)
            low, high = LIMITS[key]
            if not low <= value <= high:
                raise ValueError(f"{key} must be between {low} and {high}")
        out[key] = value
    return out


class Store:
    """The engine's SQLite call log. All writes are tiny and local, so they run inline on the event loop."""

    def __init__(self, path: str, recordings_dir: str, timezone: str = "Australia/Melbourne") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self.recordings = Path(recordings_dir)
        self.tz = ZoneInfo(timezone)
        self.listeners: set[asyncio.Queue[dict[str, Any]]] = set()
        self.close_stale_calls()

    def close_stale_calls(self) -> int:
        """Calls still 'live' when the engine starts were cut off by a restart: close them so they don't show
        as in progress for ever. The dialplan rang the house for them, so the outcome is 'fallback'."""
        cur = self.db.execute(
            "UPDATE calls SET status = 'done', outcome = COALESCE(outcome, 'fallback'), "
            "ended_at = COALESCE(ended_at, ?), "
            "flags = CASE WHEN flags LIKE '%engine_restart%' THEN flags "
            "ELSE json_insert(flags, '$[#]', 'engine_restart') END "
            "WHERE status = 'live'", (self.now(),))
        return cur.rowcount

    # ---- helpers ----
    def now(self, epoch: float | None = None) -> str:
        return dt.datetime.fromtimestamp(epoch or time.time(), self.tz).isoformat(timespec="seconds")

    def publish(self, kind: str, data: dict[str, Any]) -> None:
        for q in list(self.listeners):
            if q.qsize() < 500:  # a stuck listener loses events rather than growing memory
                q.put_nowait({"type": kind, "data": data})

    def recording_path(self, call_id: str) -> Path | None:
        if not CALL_ID.fullmatch(call_id) or ".." in call_id:
            return None
        path = (self.recordings / f"{call_id}.wav").resolve()
        root = self.recordings.resolve()
        return path if path.parent == root and path.is_file() else None

    # ---- writes from the engine ----
    def call_started(self, call_id: str, caller: str, mode: str, allowlisted: bool, caller_name: str = "",
                     epoch: float | None = None) -> None:
        """A new call, or the same call coming back after a missed transfer (then it is live again)."""
        epoch = epoch or time.time()
        self.db.execute(
            "INSERT INTO calls (id, started_at, started_epoch, caller, caller_name, mode, allowlisted) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (id) DO UPDATE SET status = 'live', ended_at = NULL",
            (call_id, self.now(epoch), epoch, caller, caller_name, mode, int(allowlisted)))
        self.publish("call_started", self.call_summary(call_id) or {})

    def t_ms(self, call_id: str) -> int:
        row = self.db.execute("SELECT started_epoch FROM calls WHERE id = ?", (call_id,)).fetchone()
        return int((time.time() - row[0]) * 1000) if row else 0

    def turn(self, call_id: str, role: str, text: str = "", *, stt_ms: int | None = None, llm_ms: int | None = None,
             first_words_ms: int | None = None, tool: str | None = None, args: Any = None, result: Any = None,
             t_ms: int | None = None) -> None:
        t = self.t_ms(call_id) if t_ms is None else t_ms
        self.db.execute(
            "INSERT INTO turns (call_id, t_ms, role, text, stt_ms, llm_ms, first_words_ms, tool, args, result) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (call_id, t, role, text[:2000], stt_ms, llm_ms, first_words_ms, tool,
             None if args is None else json.dumps(args, ensure_ascii=False)[:4000],
             None if result is None else json.dumps(result, ensure_ascii=False)[:4000]))
        self.publish("turn", {"call_id": call_id, "t_ms": t, "role": role, "text": text, "stt_ms": stt_ms,
                              "llm_ms": llm_ms, "first_words_ms": first_words_ms, "tool": tool})

    def call_ended(self, call_id: str, outcome: str, target: str = "", target_name: str = "", caller_name: str = "",
                   flags: list[str] | None = None, epoch: float | None = None) -> None:
        self.db.execute(
            "UPDATE calls SET status = 'done', ended_at = ?, outcome = ?, target = ?, target_name = ?, "
            "caller_name = CASE WHEN ? != '' THEN ? ELSE caller_name END, flags = ? WHERE id = ?",
            (self.now(epoch), outcome, target, target_name, caller_name, caller_name,
             json.dumps(sorted(set(flags or []))), call_id))
        self.publish("call_ended", self.call_summary(call_id) or {})

    def message(self, call_id: str | None, rec: dict[str, Any], epoch: float | None = None) -> int:
        cur = self.db.execute(
            "INSERT INTO messages (call_id, created_at, for_person, caller_name, caller_number, callback_number, "
            "message) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (call_id, self.now(epoch), rec.get("for_person", ""), rec.get("caller_name", ""),
             rec.get("caller_id", ""), rec.get("callback_number", ""), rec.get("message", "")))
        msg = self.get_message(cur.lastrowid) or {}
        self.publish("message", msg)
        return int(cur.lastrowid)

    def purge(self, days: int) -> int:
        """Removes calls (with their turns) older than `days`; messages stay until marked done and old."""
        cutoff = time.time() - days * 86400
        cur = self.db.execute("DELETE FROM calls WHERE started_epoch < ? AND status = 'done'", (cutoff,))
        self.db.execute("DELETE FROM messages WHERE status = 'done' AND created_at < ?", (self.now(cutoff),))
        return cur.rowcount

    # ---- lists and settings ----
    def numbers(self, kind: str) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT number FROM numbers WHERE list = ? ORDER BY number", (kind,))]

    def set_numbers(self, kind: str, numbers: list[Any]) -> list[str]:
        # Only strings and whole numbers: str({"a": 1}) has a digit in it too.
        clean = sorted({n for n in (clean_number(x) for x in numbers
                                    if isinstance(x, (str, int)) and not isinstance(x, bool)) if n})
        with self.db:
            self.db.execute("BEGIN")
            self.db.execute("DELETE FROM numbers WHERE list = ?", (kind,))
            self.db.executemany("INSERT INTO numbers (list, number, added_at) VALUES (?, ?, ?)",
                                [(kind, n, self.now()) for n in clean])
        return clean

    def overrides(self) -> dict[str, Any]:
        return {r[0]: json.loads(r[1]) for r in self.db.execute("SELECT key, value FROM settings")}

    def save_settings(self, changes: dict[str, Any]) -> None:
        self.db.executemany("INSERT INTO settings (key, value) VALUES (?, ?) "
                            "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                            [(k, json.dumps(v)) for k, v in changes.items()])

    def get_state(self, key: str) -> Any:
        r = self.db.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return json.loads(r[0]) if r else None

    def set_state(self, key: str, value: Any) -> None:
        self.db.execute("INSERT INTO state (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET "
                        "value = excluded.value", (key, json.dumps(value)))

    # ---- voice ID ----
    def voiceprint(self, person: str) -> list[float] | None:
        r = self.db.execute("SELECT embedding FROM voiceprints WHERE person = ? AND embedding IS NOT NULL",
                            (person,)).fetchone()
        return json.loads(r[0]) if r else None

    def voiceprints(self) -> dict[str, list[float]]:
        return {r[0]: json.loads(r[1]) for r in
                self.db.execute("SELECT person, embedding FROM voiceprints WHERE embedding IS NOT NULL")}

    def save_voiceprint(self, person: str, embedding: list[float], model: str, samples: int,
                        consistency: float) -> None:
        self.db.execute(
            "INSERT INTO voiceprints (person, embedding, model, samples, consistency, enrolled_at) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (person) DO UPDATE SET embedding = excluded.embedding, "
            "model = excluded.model, samples = excluded.samples, consistency = excluded.consistency, "
            "enrolled_at = excluded.enrolled_at",
            (person, json.dumps([round(float(x), 6) for x in embedding]), model, samples,
             round(float(consistency), 4), self.now()))
        self.publish("voice", {"person": person, "enrolled": True})

    def forget_voice(self, person: str) -> bool:
        """Deletes the voiceprint and the PIN: the person is back to not enrolled."""
        cur = self.db.execute("DELETE FROM voiceprints WHERE person = ?", (person,))
        self.publish("voice", {"person": person, "enrolled": False})
        return cur.rowcount > 0

    def set_pin(self, person: str, pin_hash: str | None) -> None:
        self.db.execute(
            "INSERT INTO voiceprints (person, pin_hash, pin_set_at) VALUES (?, ?, ?) ON CONFLICT (person) "
            "DO UPDATE SET pin_hash = excluded.pin_hash, pin_set_at = excluded.pin_set_at",
            (person, pin_hash, self.now() if pin_hash else None))

    def pin_hash(self, person: str) -> str | None:
        r = self.db.execute("SELECT pin_hash FROM voiceprints WHERE person = ?", (person,)).fetchone()
        return r[0] if r else None

    def log_voice_check(self, call_id: str | None, person: str, kind: str, score: float | None, passed: bool,
                        detail: str = "") -> None:
        self.db.execute("INSERT INTO voice_checks (time, call_id, person, kind, score, passed, detail) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (self.now(), call_id, person, kind, None if score is None else round(float(score), 4),
                         int(passed), detail[:200]))
        self.publish("voice_check", {"person": person, "kind": kind, "passed": passed})

    def voice_people(self) -> dict[str, dict[str, Any]]:
        out = {}
        for r in self.db.execute("SELECT person, embedding IS NOT NULL, model, samples, consistency, enrolled_at, "
                                 "pin_hash IS NOT NULL, pin_set_at FROM voiceprints"):
            out[r[0]] = {"enrolled": bool(r[1]), "model": r[2], "samples": r[3], "consistency": r[4],
                         "enrolled_at": r[5], "pin_set": bool(r[6]), "pin_set_at": r[7]}
        return out

    def voice_checks(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT id, time, call_id, person, kind, score, passed, detail FROM voice_checks "
                               "ORDER BY id DESC LIMIT ?", (limit,))
        return [{"id": r[0], "time": r[1], "call_id": r[2], "person": r[3], "kind": r[4], "score": r[5],
                 "passed": bool(r[6]), "detail": r[7]} for r in rows]

    def failed_checks_since(self, person: str, kind: str, since_epoch: float) -> int:
        return self.db.execute("SELECT COUNT(*) FROM voice_checks WHERE person = ? AND kind = ? AND passed = 0 "
                               "AND time >= ?", (person, kind, self.now(since_epoch))).fetchone()[0]

    # ---- reads for the API ----
    def call_summary(self, call_id: str) -> dict[str, Any] | None:
        rows = self._calls("WHERE c.id = ?", (call_id,), 1)
        return rows[0] if rows else None

    def _calls(self, where: str, params: tuple[Any, ...], limit: int) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT c.*, (SELECT AVG(first_words_ms) FROM turns t WHERE t.call_id = c.id "
            "AND t.first_words_ms IS NOT NULL) AS fw FROM calls c " + where +
            " ORDER BY c.started_epoch DESC LIMIT ?", (*params, limit)).fetchall()
        out = []
        for r in rows:
            end = dt.datetime.fromisoformat(r["ended_at"]).timestamp() if r["ended_at"] else time.time()
            out.append({
                "id": r["id"], "started_at": r["started_at"], "ended_at": r["ended_at"], "caller": r["caller"],
                "caller_name": r["caller_name"], "mode": r["mode"], "outcome": r["outcome"],
                # target is who the call went to or the message was for (a name where known); extension is the
                # house phone a transfer rang.
                "target": r["target_name"] or r["target"], "target_name": r["target_name"],
                "extension": r["target"], "status": r["status"],
                "allowlisted": bool(r["allowlisted"]), "flags": json.loads(r["flags"] or "[]"),
                "duration_s": max(0, round(end - r["started_epoch"])),
                "first_words_ms_avg": None if r["fw"] is None else round(r["fw"]),
                "recording": self.recording_path(r["id"]) is not None,
            })
        return out

    def list_calls(self, limit: int = 50, before: str | None = None) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        if before:
            return self._calls("WHERE c.started_epoch < (SELECT started_epoch FROM calls WHERE id = ?)",
                               (before,), limit)
        return self._calls("", (), limit)

    def get_call(self, call_id: str) -> dict[str, Any] | None:
        call = self.call_summary(call_id)
        if call is None:
            return None
        call["turns"] = [
            {"t_ms": r["t_ms"], "role": r["role"], "text": r["text"], "stt_ms": r["stt_ms"], "llm_ms": r["llm_ms"],
             "first_words_ms": r["first_words_ms"], "tool": r["tool"],
             "args": json.loads(r["args"]) if r["args"] else None,
             "result": json.loads(r["result"]) if r["result"] else None}
            for r in self.db.execute("SELECT * FROM turns WHERE call_id = ? ORDER BY t_ms, id", (call_id,))]
        return call

    def get_message(self, msg_id: int) -> dict[str, Any] | None:
        r = self.db.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
        return None if r is None else {k: r[k] for k in ("id", "call_id", "created_at", "for_person", "caller_name",
                                                          "caller_number", "callback_number", "message", "status")}

    def list_messages(self, status: str = "new") -> list[dict[str, Any]]:
        where, params = ("", ()) if status == "all" else ("WHERE status = ?", (status,))
        ids = [r[0] for r in self.db.execute(f"SELECT id FROM messages {where} ORDER BY created_at DESC LIMIT 500",
                                             params)]
        return [m for m in (self.get_message(i) for i in ids) if m]

    def set_message_status(self, msg_id: int, status: str) -> dict[str, Any] | None:
        self.db.execute("UPDATE messages SET status = ?, done_at = ? WHERE id = ?",
                        (status, self.now() if status == "done" else None, msg_id))
        return self.get_message(msg_id)

    def stats(self, days: int = 30) -> dict[str, Any]:
        days = max(1, min(int(days), 366))
        today = dt.datetime.now(self.tz).date()
        dates = [(today - dt.timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]
        per = {d: {"date": d, "calls": 0, "messages": 0, "transfers": 0} for d in dates}
        first = dates[0]
        for r in self.db.execute("SELECT substr(started_at, 1, 10) AS d, COUNT(*) AS n, "
                                 "SUM(outcome = 'transfer') AS x FROM calls WHERE d >= ? GROUP BY d", (first,)):
            if r["d"] in per:
                per[r["d"]]["calls"], per[r["d"]]["transfers"] = r["n"], r["x"] or 0
        for r in self.db.execute("SELECT substr(created_at, 1, 10) AS d, COUNT(*) AS n FROM messages "
                                 "WHERE d >= ? GROUP BY d", (first,)):
            if r["d"] in per:
                per[r["d"]]["messages"] = r["n"]
        avg = self.db.execute(
            "SELECT AVG(t.first_words_ms), AVG(t.stt_ms), AVG(t.llm_ms) FROM turns t JOIN calls c "
            "ON c.id = t.call_id WHERE substr(c.started_at, 1, 10) >= ?", (first,)).fetchone()

        def rnd(x: float | None) -> int | None:
            return None if x is None else round(x)

        return {"per_day": list(per.values()), "avg_first_words_ms": rnd(avg[0]), "avg_stt_ms": rnd(avg[1]),
                "avg_llm_ms": rnd(avg[2])}

    def last_call_at(self) -> str | None:
        r = self.db.execute("SELECT started_at FROM calls ORDER BY started_epoch DESC LIMIT 1").fetchone()
        return r[0] if r else None


# ---- update check: the ONLY thing that reaches outside the LAN, and only when someone presses the button ----
UPDATE_REPOS = {"engine": "olliemaller/nec-ai-attendant", "dashboard": "olliemaller/nec-ai-attendant-dashboard"}
UPDATE_TIMEOUT_S = 6.0


def version_key(v: str) -> tuple[int, ...] | None:
    m = re.fullmatch(r"v?(\d+(?:\.\d+)*)", str(v or "").strip())
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


def is_newer(latest: str | None, installed: str | None) -> bool:
    if not latest or not installed:
        return False
    a, b = version_key(latest), version_key(installed)
    return a > b if a is not None and b is not None else False


async def http_get_json(url: str) -> tuple[int, Any]:
    """GET url with a short timeout (no credentials, a generic user agent): (status, JSON or None)."""
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=UPDATE_TIMEOUT_S)
    headers = {"Accept": "application/json", "User-Agent": "nec-ai-attendant-update-check"}
    async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session, session.get(url) as resp:
        try:
            data = await resp.json(content_type=None)
        except ValueError:
            data = None
        return resp.status, data


class Updates:
    """GET /api/v1/updates shows the last result (never contacts anything); POST /api/v1/updates/check asks
    GitHub (and, for models, Hugging Face) what's newest. Applying an update stays a manual deploy."""

    def __init__(self, store: Store, installed: Callable[[], dict[str, str]],
                 models: Callable[[], list[dict[str, str]]] | None = None,
                 fetch: Callable[[str], Any] = http_get_json) -> None:
        self.store = store
        self.installed = installed
        self.models = models or list
        self.fetch = fetch
        self.lock = asyncio.Lock()

    def cached(self) -> dict[str, Any]:
        return self.store.get_state("updates") or {"checked_at": None, "ok": None, "any_newer": False,
                                                   "components": []}

    async def _release(self, name: str, repo: str, installed: str | None) -> dict[str, Any]:
        item: dict[str, Any] = {"name": name, "kind": "app", "source": f"github:{repo}", "installed": installed,
                                "latest": None, "newer": False, "url": f"https://github.com/{repo}/releases",
                                "error": None}
        try:
            code, data = await self.fetch(f"https://api.github.com/repos/{repo}/releases/latest")
            if code == 404:
                item["error"] = "no releases published yet"
            elif code != 200 or not isinstance(data, dict):
                item["error"] = f"GitHub answered {code}"
            else:
                item["latest"] = str(data.get("tag_name") or "").lstrip("v") or None
                item["url"] = str(data.get("html_url") or item["url"])
                item["newer"] = is_newer(item["latest"], installed)
        except Exception as exc:  # noqa: BLE001 - no network, DNS, timeout: report it, don't fail the check
            item["error"] = f"couldn't reach GitHub ({type(exc).__name__})"
        return item

    async def _model(self, model: dict[str, str]) -> dict[str, Any]:
        repo, installed = model["repo"], model.get("revision") or None
        item: dict[str, Any] = {"name": model["name"], "kind": "model", "source": f"huggingface:{repo}",
                                "installed": installed, "latest": None, "newer": False,
                                "url": f"https://huggingface.co/{repo}", "error": None}
        try:
            code, data = await self.fetch(f"https://huggingface.co/api/models/{repo}/revision/main")
            if code != 200 or not isinstance(data, dict) or not data.get("sha"):
                item["error"] = f"Hugging Face answered {code}"
            else:
                item["latest"] = str(data["sha"])
                item["newer"] = bool(installed) and item["latest"] != installed
        except Exception as exc:  # noqa: BLE001
            item["error"] = f"couldn't reach Hugging Face ({type(exc).__name__})"
        return item

    async def check(self, dashboard_version: str | None = None) -> dict[str, Any]:
        async with self.lock:  # one check at a time; a second press waits for the first and gets its result
            installed = dict(self.installed())
            if dashboard_version:
                installed["dashboard"] = dashboard_version
            jobs = [self._release(name, repo, installed.get(name)) for name, repo in UPDATE_REPOS.items()]
            jobs += [self._model(m) for m in self.models()]
            components = list(await asyncio.gather(*jobs))
            result = {"checked_at": self.store.now(), "ok": all(c["error"] is None for c in components),
                      "any_newer": any(c["newer"] for c in components), "components": components}
            self.store.set_state("updates", result)
            return result


def make_api(store: Store, token: str, status: Callable[[], dict[str, Any]],
             settings: Callable[[], dict[str, Any]], apply_settings: Callable[[dict[str, Any]], None],
             updates: Updates | None = None, voice: Any = None, engine: Any = None) -> Any:
    """The aiohttp application for the engine API. `token` must be non-empty."""
    from aiohttp import WSMsgType, web

    if not token:
        raise ValueError("the API needs an api_token")
    expected = f"Bearer {token}".encode()

    @web.middleware
    async def auth(request: web.Request, handler: Any) -> web.StreamResponse:
        got = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(got, expected):
            return web.json_response({"error": "unauthorised"}, status=401)
        return await handler(request)

    def bad(msg: str, code: int = 400) -> web.Response:
        return web.json_response({"error": msg}, status=code)

    async def body(request: web.Request) -> Any:
        try:
            return await request.json()
        except (ValueError, UnicodeDecodeError):
            return None

    async def get_status(_: web.Request) -> web.Response:
        return web.json_response(status())

    async def get_calls(request: web.Request) -> web.Response:
        try:
            limit = int(request.query.get("limit", 50))
        except ValueError:
            return bad("limit must be a number")
        return web.json_response(store.list_calls(limit, request.query.get("before") or None))

    async def get_call(request: web.Request) -> web.Response:
        call = store.get_call(request.match_info["id"])
        return web.json_response(call) if call else bad("no such call", 404)

    async def get_recording(request: web.Request) -> web.StreamResponse:
        path = store.recording_path(request.match_info["id"])
        if path is None:
            return bad("no recording", 404)
        return web.FileResponse(path, headers={"Content-Type": "audio/wav", "Cache-Control": "private, no-store"})

    async def get_messages(request: web.Request) -> web.Response:
        status_ = request.query.get("status", "new")
        if status_ not in ("new", "done", "all"):
            return bad("status must be new, done or all")
        return web.json_response(store.list_messages(status_))

    async def post_message(request: web.Request) -> web.Response:
        data = await body(request)
        try:
            msg_id = int(request.match_info["id"])
        except ValueError:
            return bad("no such message", 404)
        if not isinstance(data, dict) or data.get("status") not in ("new", "done"):
            return bad('body must be {"status": "done"} or {"status": "new"}')
        msg = store.set_message_status(msg_id, data["status"])
        return web.json_response(msg) if msg else bad("no such message", 404)

    async def get_list(request: web.Request) -> web.Response:
        return web.json_response(store.numbers(request.match_info["kind"]))

    async def put_list(request: web.Request) -> web.Response:
        data = await body(request)
        if not isinstance(data, list) or len(data) > 5000:
            return bad("body must be a list of phone numbers")
        return web.json_response(store.set_numbers(request.match_info["kind"], data))

    async def get_settings(_: web.Request) -> web.Response:
        return web.json_response(settings())

    async def put_settings(request: web.Request) -> web.Response:
        data = await body(request)
        if not isinstance(data, dict):
            return bad("body must be an object")
        try:
            changes = check_settings(data)
        except ValueError as exc:
            return bad(str(exc))
        try:
            apply_settings(changes)  # first: the engine can still refuse a value (a voice it doesn't have)
        except ValueError as exc:
            return bad(str(exc))
        store.save_settings(changes)
        return web.json_response(settings())

    async def get_stats(request: web.Request) -> web.Response:
        try:
            return web.json_response(store.stats(int(request.query.get("days", 30))))
        except ValueError:
            return bad("days must be a number")

    async def events(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        store.listeners.add(q)

        async def pump() -> None:
            try:
                while True:
                    await ws.send_json(await q.get())
            except (ConnectionError, RuntimeError):  # the client went away mid-send
                pass

        sender = asyncio.create_task(pump())
        try:
            async for msg in ws:  # the client only has to keep the socket open
                if msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            sender.cancel()
            store.listeners.discard(q)
        return ws

    async def get_updates(_: web.Request) -> web.Response:
        if updates is None:
            return bad("update checks are off", 404)
        return web.json_response(updates.cached())

    async def post_updates_check(request: web.Request) -> web.Response:
        if updates is None:
            return bad("update checks are off", 404)
        data = await body(request) if request.can_read_body else {}
        if data is None or not isinstance(data, dict):
            return bad('body must be empty or {"dashboard_version": "1.2.3"}')
        dash = data.get("dashboard_version")
        if dash is not None and (not isinstance(dash, str)
                                 or not re.fullmatch(r"v?\d+(\.\d+){0,3}[0-9A-Za-z.+-]{0,20}", dash)):
            return bad("dashboard_version must be a version such as 1.2.3")
        return web.json_response(await updates.check(dash))

    # ---- voice ID (voice is the engine's VoiceControl: summary(), arm(person), cancel(), set_pin(...)) ----
    async def get_voice(_: web.Request) -> web.Response:
        if voice is None:
            return bad("voice ID is off", 404)
        return web.json_response(voice.summary())

    async def post_enrol(request: web.Request) -> web.Response:
        if voice is None:
            return bad("voice ID is off", 404)
        data = await body(request)
        if not isinstance(data, dict) or not isinstance(data.get("person"), str):
            return bad('body must be {"person": "<name from the directory>"}')
        try:
            return web.json_response(voice.arm(data["person"]))
        except ValueError as exc:
            return bad(str(exc))

    async def delete_enrol(_: web.Request) -> web.Response:
        if voice is None:
            return bad("voice ID is off", 404)
        voice.cancel()
        return web.json_response({"ok": True})

    async def delete_voice(request: web.Request) -> web.Response:
        if voice is None:
            return bad("voice ID is off", 404)
        try:
            return web.json_response({"ok": voice.forget(request.match_info["person"])})
        except ValueError as exc:
            return bad(str(exc), 404)

    async def put_pin(request: web.Request) -> web.Response:
        if voice is None:
            return bad("voice ID is off", 404)
        data = await body(request)
        pin = data.get("pin") if isinstance(data, dict) else None
        if pin is not None and not isinstance(pin, str):
            return bad('body must be {"pin": "4 to 6 digits"} or {"pin": null} to remove it')
        try:
            voice.set_pin(request.match_info["person"], pin)
        except ValueError as exc:
            return bad(str(exc))
        return web.json_response({"ok": True})

    # ---- other homes' tokens, restart and installing updates (engine is the App) ----
    async def get_homes(_: web.Request) -> web.Response:
        if engine is None:
            return bad("not available", 404)
        return web.json_response(engine.homes_status())

    async def put_home_token(request: web.Request) -> web.Response:
        if engine is None:
            return bad("not available", 404)
        data = await body(request)
        token = data.get("token") if isinstance(data, dict) else None
        if token is not None and not isinstance(token, str):
            return bad('body must be {"token": "..."} or {"token": null} to remove it')
        try:
            engine.set_home_token(request.match_info["key"], token)
        except KeyError:
            return bad("no home with that key", 404)
        except ValueError as exc:
            return bad(str(exc))
        return web.json_response(engine.homes_status())

    async def post_restart(_: web.Request) -> web.Response:
        if engine is None:
            return bad("not available", 404)
        try:
            engine.restart()
        except RuntimeError as exc:
            return bad(str(exc), 409)
        return web.json_response({"ok": True, "restarting": True})

    async def get_install(_: web.Request) -> web.Response:
        if engine is None:
            return bad("not available", 404)
        try:
            return web.json_response(engine.install_status())
        except FileNotFoundError as exc:
            return bad(str(exc), 404)

    async def post_install(request: web.Request) -> web.Response:
        if engine is None:
            return bad("not available", 404)
        data = await body(request)
        if not isinstance(data, dict):
            return bad('body must be {"component": "engine"|"dashboard", "version": "1.2.3"}')
        try:
            return web.json_response(engine.install(str(data.get("component", "")), str(data.get("version", ""))))
        except FileNotFoundError as exc:
            return bad(str(exc), 404)
        except ValueError as exc:
            return bad(str(exc))
        except RuntimeError as exc:
            return bad(str(exc), 409)

    app = web.Application(middlewares=[auth], client_max_size=256 * 1024)
    app.router.add_get("/api/v1/homes", get_homes)
    app.router.add_put("/api/v1/homes/{key}/token", put_home_token)
    app.router.add_post("/api/v1/restart", post_restart)
    app.router.add_get("/api/v1/updates/install", get_install)
    app.router.add_post("/api/v1/updates/install", post_install)
    app.router.add_get("/api/v1/voice", get_voice)
    app.router.add_post("/api/v1/voice/enrol", post_enrol)
    app.router.add_delete("/api/v1/voice/enrol", delete_enrol)
    app.router.add_delete("/api/v1/voice/people/{person}", delete_voice)
    app.router.add_put("/api/v1/voice/people/{person}/pin", put_pin)
    app.router.add_get("/api/status", get_status)
    app.router.add_get("/api/calls", get_calls)
    app.router.add_get("/api/calls/{id}", get_call)
    app.router.add_get("/api/calls/{id}/recording", get_recording)
    app.router.add_get("/api/messages", get_messages)
    app.router.add_post("/api/messages/{id}", post_message)
    app.router.add_get("/api/lists/{kind:allow|block}", get_list)
    app.router.add_put("/api/lists/{kind:allow|block}", put_list)
    app.router.add_get("/api/settings", get_settings)
    app.router.add_put("/api/settings", put_settings)
    app.router.add_get("/api/stats", get_stats)
    app.router.add_get("/api/events", events)
    app.router.add_get("/api/v1/updates", get_updates)
    app.router.add_post("/api/v1/updates/check", post_updates_check)
    return app


async def start_api(app: Any, host: str, port: int) -> Any:
    from aiohttp import web

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    LOG.info("HTTP API on %s:%d", host, port)
    return runner


def standalone(db: str, recordings: str, token: str, host: str, port: int, timezone: str) -> None:
    """Serves the API from a database without the call engine (dashboard development and demos)."""
    store = Store(db, recordings, timezone)
    started = time.time()
    defaults = {"answering_outside": True, "voice": "af_heart", "barge_rms": 450, "barge_echo_factor": 2.5,
                "max_call_seconds": 300, "record_calls": True, "after_hours_enabled": True,
                "after_hours_start": "22:00", "after_hours_end": "07:00"}

    def settings() -> dict[str, Any]:
        return {**defaults, **{k: v for k, v in store.overrides().items() if k in SETTINGS}}

    def status() -> dict[str, Any]:
        live = store.db.execute("SELECT COUNT(*) FROM calls WHERE status = 'live'").fetchone()[0]
        return {"version": VERSION, "uptime_s": round(time.time() - started),
                "answering_outside": settings()["answering_outside"], "active_calls": live,
                "models": {"stt": "faster-whisper large-v3-turbo (demo)", "tts": f"kokoro {settings()['voice']}",
                           "llm": "qwen3-30b-a3b (demo)"},
                "last_call_at": store.last_call_at()}

    async def run() -> None:
        updates = Updates(store, lambda: {"engine": VERSION})
        await start_api(make_api(store, token, status, settings, lambda _: None, updates), host, port)
        await asyncio.Event().wait()

    asyncio.run(run())


def main() -> None:
    p = argparse.ArgumentParser(description="NEC AI attendant API without the call engine")
    p.add_argument("--db", required=True)
    p.add_argument("--recordings", default="recordings")
    p.add_argument("--token-file", required=True)
    p.add_argument("--listen", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--timezone", default="Australia/Melbourne")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    standalone(a.db, a.recordings, Path(a.token_file).read_text().strip(), a.listen, a.port, a.timezone)


if __name__ == "__main__":
    main()
