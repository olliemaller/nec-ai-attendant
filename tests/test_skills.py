"""Skills for AVA: routing by caller class, MCP tools keyed on the engine's call id, and the end-of-call log."""
from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

import attendant as at

TOKEN = "t" * 32


def skills_for(tmp_path, monkeypatch, **over):
    cfg = at.load_config(None)
    cfg["directory"] = {"103": "Alex", "104": "Sam", "101": "the kitchen"}
    cfg["db_file"] = str(tmp_path / "attendant.db")
    cfg["messages_file"] = str(tmp_path / "m.jsonl")
    cfg["calls_file"] = str(tmp_path / "c.jsonl")
    cfg["recordings_dir"] = str(tmp_path / "rec")
    cfg["skills_peers"] = ["127.0.0.1"]
    cfg.update(over)
    app = at.App(cfg, load_models=False)
    events = []

    async def ha_event(info, stage, **extra):
        events.append((stage, extra))

    monkeypatch.setattr(app, "ha_event", ha_event)
    monkeypatch.setattr(at, "after_hours_now", lambda cfg, when=None: False)
    return at.Skills(app, TOKEN), events


def meta(uid, *heard, caller="0491570156"):
    return {at.AVA_CALL_META: {"call_id": f"{uid}:3f2c", "caller_number": caller, "heard": list(heard)}}


def run(coro):
    return asyncio.run(coro)


def test_route_picks_the_agent_for_each_caller_class(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.store.set_numbers("allow", ["0491570100"])
    skills.app.store.set_numbers("block", ["0491570199"])
    assert skills.route("103", "1.1") == "household_internal"
    assert skills.route("0491570100", "1.2") == "receptionist"
    assert skills.route("0491570156", "1.3") == "receptionist_screen"
    assert skills.route("0491570199", "1.4") == "block"
    assert skills.app.store.get_call("1.3")["caller"] == "0491570156"  # on the dashboard from the first ring

    skills.cfg["withheld_policy"] = "message_only"
    assert skills.route("", "1.5") == "messages_only"
    skills.cfg["unknown_caller_policy"] = "message_only"
    assert skills.route("0491570157", "1.6") == "messages_only"
    assert skills.route("0491570100", "1.7") == "receptionist"  # allowlisted callers are not screened

    monkeypatch.setattr(at, "after_hours_now", lambda cfg, when=None: True)
    assert skills.route("0491570158", "1.8") == "after_hours"
    assert skills.route("0491570100", "1.9") == "receptionist"  # allowlisted: no after-hours limit
    assert skills.route("104", "1.10") == "household_internal"
    assert skills.route("x", "bad id/..") == "messages_only"  # nothing to key on: the safest Agent


def test_take_message_runs_the_attendant_guards(tmp_path, monkeypatch):
    skills, events = skills_for(tmp_path, monkeypatch)
    skills.route("0491570156", "2.1")
    said = ("Is Sam there?", "My name is Alex Taylor.", "Could Sam call me back about Saturday?")

    made_up = run(skills.call_tool("take_message", {"caller_name": "Jordan Lee", "message": "call back",
                                                    "for_person": "Sam"}, meta("2.1", *said)))
    assert made_up["ok"] is False and "hasn't said that name" in made_up["error"]

    ok = run(skills.call_tool("take_message", {
        "caller_name": "Alex Taylor", "for_person": "Sam", "callback_number": "0491 570 999",
        "message": "Could Sam call me back about Saturday?"}, meta("2.1", *said)))
    assert ok == {"ok": True, "saved": True}
    saved = json.loads((tmp_path / "m.jsonl").read_text().splitlines()[0])
    assert saved["caller_id"] == "0491570156"  # the real caller ID, not anything the model wrote
    assert saved["callback_number"] == "0491570156"  # a number the caller never said isn't trusted
    assert saved["callback_number_unverified"] == "0491 570 999"
    assert ("message", {"for_person": "Sam", "callback_number": "0491570156",
                        "message": "Could Sam call me back about Saturday?"}) in events
    assert skills.app.store.list_messages()[0]["call_id"] == "2.1"


def test_tools_need_the_engines_call_id(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    for bad in (None, {}, {"ava/call": {"call_id": ""}}, {"ava/call": "x"}):
        result = run(skills.call_tool("take_message", {"caller_name": "A", "message": "b"}, bad))
        assert result["ok"] is False and "which call" in result["error"]
    assert run(skills.call_tool("transfer_call", {"extension": "103"}, meta("3.1")))["ok"] is False


def test_outside_callers_get_no_messages_or_house_control(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.route("0491570156", "4.1")
    assert run(skills.call_tool("read_messages", {}, meta("4.1")))["ok"] is False
    house = run(skills.call_tool("house_control", {"request": "turn on the kitchen light"}, meta("4.1")))
    assert house["ok"] is False
    skills.app.store.set_numbers("block", ["0491570199"])
    skills.route("0491570199", "4.2")
    assert run(skills.call_tool("take_message", {"caller_name": "A", "message": "b"},
                                meta("4.2", caller="0491570199")))["error"] == "not available on this call"


def test_house_control_from_a_house_phone(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    asked = []

    async def ha_converse(info, request, home=""):
        asked.append((info.mode, request, home))
        return {"ok": True, "speech": "Turned on the kitchen light."}

    monkeypatch.setattr(skills.app, "ha_converse", ha_converse)
    skills.route("103", "5.1")
    result = run(skills.call_tool("house_control", {"request": "turn on the kitchen light"}, meta("5.1", caller="103")))
    assert result["ok"] is True and asked == [("internal", "turn on the kitchen light", "")]
    blocked = run(skills.call_tool("house_control", {"request": "unlock the front door"}, meta("5.1", caller="103")))
    assert blocked["ok"] is False and "Home Assistant app" in blocked["error"]


def test_call_end_is_logged_for_the_dashboard(tmp_path, monkeypatch):
    skills, events = skills_for(tmp_path, monkeypatch)
    skills.route("0491570156", "6.1")
    run(skills.call_ended({"call_id": "6.1:abc", "outcome": "completed", "transcript": [
        {"role": "assistant", "content": "Hi, how can I help?"},
        {"role": "user", "content": "Is Sam there?"},
        {"role": "tool", "content": "{}"},
    ]}))
    call = skills.app.store.get_call("6.1")
    assert call["status"] == "done" and call["outcome"] == "hangup"
    assert [t["role"] for t in call["turns"]] == ["attendant", "caller"]
    assert ("ended", {"outcome": "hangup"}) in events
    run(skills.call_ended({"call_id": "6.1"}))  # a second webhook for the same call does nothing
    assert "6.1" not in skills.calls


def test_http_needs_peer_and_token_and_speaks_mcp(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)

    async def go():
        async with TestClient(TestServer(skills.web_app())) as client:
            assert (await client.get("/ava/route", params={"caller": "103", "uid": "7.1"})).status == 401
            r = await client.get("/ava/route", params={"caller": "103", "uid": "7.1", "token": TOKEN})
            assert r.status == 200 and await r.text() == "household_internal"
            auth = {"Authorization": f"Bearer {TOKEN}"}
            init = await (await client.post("/mcp", headers=auth, json={
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}}})).json()
            assert init["result"]["protocolVersion"] == "2025-06-18"
            note = await client.post("/mcp", headers=auth, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
            assert note.status == 202
            listed = await (await client.post("/mcp", headers=auth, json={
                "jsonrpc": "2.0", "id": 2, "method": "tools/list"})).json()
            assert [t["name"] for t in listed["result"]["tools"]] == ["take_message", "read_messages", "house_control"]
            called = await (await client.post("/mcp", headers=auth, json={
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "read_messages", "arguments": {}, "_meta": meta("7.1", caller="103")}})).json()
            assert called["result"]["isError"] is False
            assert json.loads(called["result"]["content"][0]["text"])["ok"] is False

        skills.cfg["skills_peers"] = ["192.0.2.60"]
        async with TestClient(TestServer(skills.web_app())) as client:
            r = await client.get("/ava/route", params={"caller": "103", "uid": "7.2", "token": TOKEN})
            assert r.status == 403

    run(go())


@pytest.mark.parametrize("token", ["", "short"])
def test_skills_stay_off_without_a_proper_token(tmp_path, monkeypatch, token):
    path = tmp_path / "skills.token"
    path.write_text(token)
    skills, _ = skills_for(tmp_path, monkeypatch, skills_port=18097, skills_token_file=str(path))
    assert run(at.start_skills(skills.app)) is None
