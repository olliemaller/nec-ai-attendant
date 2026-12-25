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
    cfg["learn_callers"] = False  # a note after each call would ask a model
    cfg["voice_challenge_rounds"] = 1  # the older tests script one round; the 0.12 tests set 2
    cfg.update(over)
    app = at.App(cfg, load_models=False)
    events = []

    async def ha_event(info, stage, **extra):
        events.append((stage, extra))

    monkeypatch.setattr(app, "ha_event", ha_event)
    monkeypatch.setattr(at, "after_hours_now", lambda cfg, when=None: False)
    app.skills = at.Skills(app, TOKEN)  # as start_skills does
    return app.skills, events


def meta(uid, *heard, caller="0491570156"):
    return {at.AVA_CALL_META: {"call_id": f"{uid}:3f2c", "caller_number": caller, "heard": list(heard)}}


def run(coro):
    return asyncio.run(coro)


def test_route_picks_the_agent_for_each_caller_class(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.store.set_numbers("allow", ["0491570100"])
    skills.app.store.set_numbers("block", ["0491570199"])
    assert skills.route("103", "1.1", mode="internal") == "household_internal"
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
    assert skills.route("104", "1.10", mode="internal") == "household_internal"
    assert skills.route("x", "bad id/..") == "messages_only"  # nothing to key on: the safest Agent


def test_route_sends_a_known_number_to_voice_setup_while_one_is_waiting(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.store.set_numbers("allow", ["0491570100"])
    waiting = [True]
    monkeypatch.setattr(skills.app.voice, "waiting", lambda: waiting[0])
    assert skills.route("0491570100", "9.1") == "voice_setup"  # no model to ask: straight to the set-up line
    assert skills.route("0491570156", "9.2") == "receptionist_screen"  # unknown numbers never
    assert skills.route("103", "9.3", mode="internal") == "household_internal"  # house phones enrol on 900 as before
    skills.app.store.set_numbers("block", ["0491570100"])
    assert skills.route("0491570100", "9.4") == "block"
    skills.app.store.set_numbers("block", [])
    waiting[0] = False
    assert skills.route("0491570100", "9.5") == "receptionist"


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
    assert ok["ok"] is True and ok["saved"] is True
    assert ok["say"].startswith("Your message has been saved.")  # small models say it word for word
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
    skills.route("103", "5.1", mode="internal")
    result = run(skills.call_tool("house_control", {"request": "turn on the kitchen light"}, meta("5.1", caller="103")))
    assert result["ok"] is True and asked == [("internal", "turn on the kitchen light", "")]
    blocked = run(skills.call_tool("house_control", {"request": "unlock the front door"}, meta("5.1", caller="103")))
    assert blocked["ok"] is False and "Home Assistant app" in blocked["error"]


def test_look_up_only_for_house_phones_and_verified_callers(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    asked = []

    async def look_up(info, topic, day=""):
        asked.append((info.mode, topic, day))
        return {"ok": True, "result": "Today, sunny, with a top of 24 degrees."}

    monkeypatch.setattr(skills.app, "look_up", look_up)
    skills.route("103", "7.1", mode="internal")
    assert run(skills.call_tool("look_up", {"topic": "weather"}, meta("7.1", caller="103")))["ok"] is True
    skills.route("0491570156", "7.2")
    refused = run(skills.call_tool("look_up", {"topic": "who_is_home"}, meta("7.2")))
    assert refused["ok"] is False and "not available" in refused["error"]
    skills.calls["7.2"].voice_person = "Alex"  # passed the voice check
    assert run(skills.call_tool("look_up", {"topic": "calendar", "day": "Tomorrow"}, meta("7.2")))["ok"] is True
    assert asked == [("internal", "weather", ""), ("outside", "calendar", "tomorrow")]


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
            assert r.status == 401  # the token only counts in the header
            auth = {"Authorization": f"Bearer {TOKEN}"}
            r = await client.get("/ava/route", params={"caller": "103", "uid": "7.1", "mode": "internal"},
                                 headers=auth)
            assert r.status == 200 and await r.text() == "household_internal"
            init = await (await client.post("/mcp", headers=auth, json={
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}}})).json()
            assert init["result"]["protocolVersion"] == "2025-06-18"
            note = await client.post("/mcp", headers=auth, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
            assert note.status == 202
            listed = await (await client.post("/mcp", headers=auth, json={
                "jsonrpc": "2.0", "id": 2, "method": "tools/list"})).json()
            assert [t["name"] for t in listed["result"]["tools"]][:4] == ["take_message", "read_messages",
                                                                      "house_control", "look_up"]
            called = await (await client.post("/mcp", headers=auth, json={
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "read_messages", "arguments": {}, "_meta": meta("7.1", caller="103")}})).json()
            assert called["result"]["isError"] is False
            assert json.loads(called["result"]["content"][0]["text"])["ok"] is False

        skills.cfg["skills_peers"] = ["192.0.2.60"]
        async with TestClient(TestServer(skills.web_app())) as client:
            r = await client.get("/ava/route", params={"caller": "103", "uid": "7.2"},
                                 headers={"Authorization": f"Bearer {TOKEN}"})
            assert r.status == 403

    run(go())


@pytest.mark.parametrize("token", ["", "short"])
def test_skills_stay_off_without_a_proper_token(tmp_path, monkeypatch, token):
    path = tmp_path / "skills.token"
    path.write_text(token)
    skills, _ = skills_for(tmp_path, monkeypatch, skills_port=18097, skills_token_file=str(path))
    assert run(at.start_skills(skills.app)) is None


class FakeListening:
    def __init__(self, answers):
        self.answers = answers  # shared with the tap: each listen takes the next answer
        self.caller, self.heard = [], []

    async def answer(self, since, within):
        return self.answers.pop(0)

    async def pin(self, since):
        return self.answers.pop(0)


class FakeTap:
    def __init__(self, *answers):
        self.answers, self.stopped, self.listened, self.by_channel = list(answers), 0, [], {}

    async def listen(self, call_id, digits=False):
        self.listened.append((call_id, digits))
        return FakeListening(self.answers)

    async def stop(self, listening):
        self.stopped += 1


def voice_ready(skills, monkeypatch, verdicts, pin=True):
    """Alex enrolled (with a PIN unless pin=False); judge_voice returns the given (passed, words_ok) in turn."""
    monkeypatch.setattr(skills.app, "voice", type("V", (), {
        "enrolled_people": lambda self: ["Alex"], "locked": lambda self, p, k, info=None: False,
        "has_pin": lambda self, p: pin})())
    monkeypatch.setattr(skills.app.store, "voiceprint", lambda person: [1.0])
    seen = []

    async def judge(app, info, person, phrase, text, utt, started, late, round_no=None):
        seen.append((person, utt, late))
        return verdicts.pop(0)

    monkeypatch.setattr(at, "judge_voice", judge)
    monkeypatch.setattr("voiceid.challenge_phrase", lambda rng=None: "golden tractor")  # one pair: one answer a round
    return seen


def test_voice_check_on_an_ava_call(tmp_path, monkeypatch):
    skills, events = skills_for(tmp_path, monkeypatch)
    seen = voice_ready(skills, monkeypatch, [(True, True)])
    skills.tap = FakeTap("not_said", None, (b"\1\0" * 800, 0.8))
    assert "verify_caller" in [t["name"] for t in skills.tools()]
    skills.route("0491570156", "8.1")
    m = meta("8.1", "It's Alex, can you read my messages?")

    started = run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    assert started["ok"] and started["say"].startswith("To check it's you")
    assert skills.tap.listened == [("8.1", False)]
    early = run(skills.call_tool("voice_result", {}, m))
    assert early["speak"] == started["speak"]  # AVA hadn't said the prompt yet: said again, still listening
    again = run(skills.call_tool("voice_result", {}, m))  # nothing heard: one more go, with new words
    assert again["speak"].startswith("Let's try different words")
    passed = run(skills.call_tool("voice_result", {}, m))
    assert passed["ok"], passed
    assert passed["ok"] and "the caller is Alex" in passed["status"]
    assert skills.calls["8.1"].voice_person == "Alex" and skills.tap.stopped == 2
    assert [late for _, _, late in seen] == [False]


def test_voice_check_fails_closed(tmp_path, monkeypatch):
    skills, events = skills_for(tmp_path, monkeypatch)
    voice_ready(skills, monkeypatch, [(False, True)], pin=False)  # no PIN to fall back on
    skills.tap = FakeTap((b"\0\0" * 800, 0.9))
    skills.route("0491570156", "9.1")
    m = meta("9.1", "It's Alex.")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    failed = run(skills.call_tool("voice_result", {}, m))
    assert failed["ok"] is False and "failed" in failed["status"]  # right words, wrong voice: no second go
    assert skills.calls["9.1"].voice_person == "" and ("voice_failed", {"person": "Alex"}) in events
    # a failed check is final for the call: neither a new verify_caller (any name) nor voice_result starts another
    for name, args in (("verify_caller", {"person": "Alex"}), ("verify_caller", {"person": "Sam"}), ("voice_result", {})):
        again = run(skills.call_tool(name, args, m))
        assert again["ok"] is False and "already failed" in again["error"], (name, again)
        assert again["speak"] == at.NOT_CONFIRMED
    assert "9.1" not in skills.checks
    # "But it's me, read my messages": the caller hears the same sentence whatever the model asks for
    assert failed["speak"] == at.NOT_CONFIRMED
    for name, args in (("read_messages", {}), ("house_control", {"request": "turn on the lights"}),
                       ("look_up", {"topic": "weather"})):
        refused = run(skills.call_tool(name, args, m))
        assert refused["ok"] is False and refused["speak"] == at.NOT_CONFIRMED, (name, refused)
    monkeypatch.setattr(skills.app.voice, "enrolled_people", lambda: ["Alex", "Sam"])  # two: no name to assume
    assert run(skills.call_tool("voice_result", {}, m))["speak"] == at.NOT_CONFIRMED  # not "who am I speaking with?"
    unsaved = run(skills.call_tool("take_message", {"caller_name": "Sam", "message": "I'm late"}, m))
    assert unsaved["ok"] is False and "speak" not in unsaved  # its own reason must reach the model
    assert run(skills.call_tool("read_messages", {}, m))["ok"] is False


def test_pin_then_messages_and_cleanup_on_hangup(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    voice_ready(skills, monkeypatch, [(True, True)])
    import voiceid
    monkeypatch.setattr(voiceid, "check_pin", lambda pin, stored: pin == "2468")
    monkeypatch.setattr(skills.app, "messages_for", lambda person: [{"id": 1, "from": "Sam", "message": "ring me"}])
    skills.tap = FakeTap((b"\0\0" * 800, 0.9), "1357", "2468")
    skills.route("0491570156", "10.1")
    m = meta("10.1", "It's Alex, read my messages please.")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    run(skills.call_tool("voice_result", {}, m))
    asked = run(skills.call_tool("read_messages", {}, m))
    assert asked["ok"] and "PIN" in asked["say"] and skills.tap.listened[-1] == ("10.1", True)
    wrong = run(skills.call_tool("pin_result", {}, m))
    assert wrong["ok"] is False and "wrong" in wrong["error"]
    run(skills.call_tool("read_messages", {}, m))
    right = run(skills.call_tool("pin_result", {}, m))
    assert right["ok"], right
    assert right["ok"] and "From Sam: ring me." in right["speak"] and len(right["messages"]) == 1

    run(skills.pin_start(skills.calls["10.1"], {"then": "messages"}))  # a check left running...
    stopped = skills.tap.stopped
    run(skills.call_ended({"call_id": "10.1:3f2c"}))  # ...is stopped when the call ends
    assert skills.tap.stopped == stopped + 1 and "10.1" not in skills.checks


def test_the_challenge_is_two_words_at_a_time(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    seen = voice_ready(skills, monkeypatch, [(True, True)])
    monkeypatch.setattr("voiceid.challenge_phrase", lambda rng=None: "golden tractor pink koala blue rocket")
    skills.tap = FakeTap((b"\1\0" * 800, 0.9), "not_said", (b"\2\0" * 800, 2.6), (b"\3\0" * 800, 0.8))
    skills.route("0400000000", "16.1")
    m = meta("16.1", caller="0400000000")
    started = run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    assert started["speak"] == started["say"] == "To check it's you, please say these words after me. golden tractor."
    skills.checks["16.1"]["listening"].caller.append("old audio")
    second = run(skills.call_tool("voice_result", {}, m))
    assert second["speak"] == second["say"] == "Thanks. Now please say these two words: pink koala." and not seen
    assert skills.checks["16.1"]["listening"].caller == []
    assert run(skills.call_tool("voice_result", {}, m))["speak"] == second["speak"]  # never said: nothing is skipped
    third = run(skills.call_tool("verify_caller", {"person": "Alex"}, m))  # AVA asks again: the same check goes on
    assert third["say"] == "Thanks. Now please say these two words: blue rocket." and skills.calls["16.1"].voice_person == ""
    assert run(skills.call_tool("voice_result", {}, m))["ok"]
    # judged once, on all three answers together, and one slow start makes the whole answer late
    assert seen == [("Alex", b"\1\0" * 800 + b"\2\0" * 800 + b"\3\0" * 800, True)]
    assert len(skills.tap.listened) == 1 and skills.tap.stopped == 1


def test_no_answer_to_a_later_pair_fails_the_go(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    seen = voice_ready(skills, monkeypatch, [])
    monkeypatch.setattr("voiceid.challenge_phrase", lambda rng=None: "golden tractor pink koala")
    skills.tap = FakeTap((b"\0\0" * 800, 0.9), None)
    skills.route("0400000000", "16.2")
    m = meta("16.2", caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    run(skills.call_tool("voice_result", {}, m))
    res = run(skills.call_tool("voice_result", {}, m))
    assert res["speak"].startswith("Let's try different words") and not seen  # all of it again, with new words
    assert skills.checks["16.2"]["tries"] == 2 and not skills.checks["16.2"]["answers"]


def test_an_allowlisted_number_gives_the_pin_then_still_needs_the_voice(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    import voiceid
    monkeypatch.setattr(voiceid, "check_pin", lambda pin, stored: pin == "2468")
    skills.app.store.set_numbers("allow", ["0491570100"])
    skills.route("0491570100", "19.1")
    voice_ready(skills, monkeypatch, [(True, True)])
    monkeypatch.setattr(skills.app, "messages_for", lambda person: [{"id": 1, "from": "Sam", "message": "ring me"}])
    skills.tap = FakeTap("2468", (b"\0\0" * 800, 0.9))
    m = meta("19.1", "It's Alex, read my messages please.", caller="0491570100")
    asked = run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    assert asked["ok"] and asked["say"] == "Please type your PIN on the keypad, then the hash key."
    pinned = run(skills.call_tool("pin_result", {}, m))  # the right PIN: the voice check follows
    assert pinned["ok"] and pinned["say"].startswith("Thanks. To check it's you, please say these words")
    info = skills.calls["19.1"]
    assert info.pin_ok and info.voice_person == "" and skills.checks["19.1"]["kind"] == "voice"
    early = run(skills.call_tool("read_messages", {}, m))  # the PIN alone reads nothing
    assert early["ok"] is False and "messages" not in early and skills.checks["19.1"]["kind"] == "voice", early
    done = run(skills.call_tool("voice_result", {}, m))
    assert done["ok"] and info.voice_person == "Alex" and info.verified_by == "voice+pin"


def test_an_allowlisted_number_with_the_wrong_pin_gets_no_voice_check(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    import voiceid
    monkeypatch.setattr(voiceid, "check_pin", lambda pin, stored: pin == "2468")
    skills.app.store.set_numbers("allow", ["0491570100"])
    skills.route("0491570100", "19.2")
    voice_ready(skills, monkeypatch, [(True, True)])
    skills.tap = FakeTap("1357")
    m = meta("19.2", "It's Alex.", caller="0491570100")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    wrong = run(skills.call_tool("pin_result", {}, m))
    info = skills.calls["19.2"]
    assert wrong["ok"] is False and not info.pin_ok and info.voice_person == "" and "19.2" not in skills.checks

def test_ava_asking_again_gets_the_running_check(tmp_path, monkeypatch):
    """AVA keeps no tool history between turns: after the caller answers it calls verify_caller (or the tool
    that needed the PIN) again. That must give the result of the check under way, not start a new one."""
    skills, _ = skills_for(tmp_path, monkeypatch)
    voice_ready(skills, monkeypatch, [(True, True)])
    import voiceid
    monkeypatch.setattr(voiceid, "check_pin", lambda pin, stored: pin == "2468")
    monkeypatch.setattr(skills.app, "messages_for", lambda person: [{"id": 1, "from": "Sam", "message": "ring me"}])
    skills.tap = FakeTap((b"\0\0" * 800, 0.9), "2468")
    skills.route("0400000000", "17.1")
    m = meta("17.1", "It's Alex, read my messages please.", caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    passed = run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    assert passed["ok"] and "the caller is Alex" in passed["status"] and len(skills.tap.listened) == 1
    asked = run(skills.call_tool("read_messages", {}, m))
    assert asked["speak"].startswith("Please type your PIN")
    right = run(skills.call_tool("read_messages", {}, m))  # asked again once the PIN is typed
    assert right["ok"] and "From Sam: ring me." in right["speak"] and len(right["messages"]) == 1
    assert len(skills.tap.listened) == 2 and "17.1" not in skills.checks


def test_a_near_miss_voice_falls_back_to_the_pin(tmp_path, monkeypatch):
    skills, events = skills_for(tmp_path, monkeypatch)
    import voiceid
    monkeypatch.setattr(voiceid, "check_pin", lambda pin, stored: pin == "2468")
    voice_ready(skills, monkeypatch, [(False, True), (False, True)])  # right words, voice not close enough
    skills.tap = FakeTap((b"\0\0" * 800, 0.9), "2468", (b"\0\0" * 800, 0.9), "1357")
    skills.route("0400000000", "18.1")
    m = meta("18.1", "It's Alex.", caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    asked = run(skills.call_tool("voice_result", {}, m))
    assert asked["ok"] and "PIN" in asked["speak"] and skills.tap.listened[-1] == ("18.1", True)
    assert skills.calls["18.1"].voice_person == ""
    right = run(skills.call_tool("verify_caller", {"person": "Alex"}, m))  # AVA asks again: the PIN result
    assert right["ok"] and "the caller is Alex" in right["status"] and "confirmed by their PIN" in right["status"]
    assert skills.calls["18.1"].voice_person == "Alex" and skills.calls["18.1"].pin_ok

    skills.route("0400000000", "18.2")
    m = meta("18.2", "It's Alex.", caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    run(skills.call_tool("voice_result", {}, m))
    wrong = run(skills.call_tool("pin_result", {}, m))
    assert wrong["ok"] is False and "failed" in wrong["status"]
    assert skills.calls["18.2"].voice_person == "" and not skills.calls["18.2"].pin_ok
    assert ("voice_failed", {"person": "Alex"}) in events
    kinds = [extra["kind"] for stage, extra in events if stage == "security"]
    assert kinds == ["pin_fallback", "pin_failed", "voice_failed"]


def pin_fallback(skills, monkeypatch, uid, verdicts, *answers):
    """Alex's voice just misses, then their PIN confirms them; returns the call's meta."""
    import voiceid
    monkeypatch.setattr(voiceid, "check_pin", lambda pin, stored: pin == "2468")
    voice_ready(skills, monkeypatch, [(False, True), *verdicts])
    skills.tap = FakeTap((b"\0\0" * 800, 0.9), "2468", *answers)
    skills.route("0400000000", uid)
    m = meta(uid, "It's Alex.", caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    run(skills.call_tool("voice_result", {}, m))
    assert run(skills.call_tool("pin_result", {}, m))["ok"]
    assert skills.calls[uid].verified_by == "pin"
    return m


def test_a_pin_alone_cant_reach_the_house_or_messages(tmp_path, monkeypatch):
    skills, events = skills_for(tmp_path, monkeypatch)
    sent = []

    async def ha_converse(info, request, home=""):
        sent.append(request)
        return {"ok": True, "result": "Done."}

    monkeypatch.setattr(skills.app, "ha_converse", ha_converse)
    m = pin_fallback(skills, monkeypatch, "30.1", [(True, True)], (b"\0\0" * 800, 0.9))
    for name, args in (("house_control", {"request": "turn on the lights"}), ("read_messages", {}),
                       ("look_up", {"topic": "who_is_home"})):
        res = run(skills.call_tool(name, args, m))
        assert res["ok"] is False and "voice match as well as your PIN" in res["error"]
    assert not sent and "30.1" not in skills.checks
    # Try the words again: a real voice match now, on top of the PIN already given.
    again = run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    assert again["ok"] and again["say"].startswith("To check it's you")
    passed = run(skills.call_tool("voice_result", {}, m))
    assert passed["ok"] and skills.calls["30.1"].verified_by == "voice+pin"
    assert run(skills.call_tool("house_control", {"request": "turn on the lights"}, m))["ok"]
    assert sent == ["turn on the lights"]  # no second PIN


def test_a_failed_retry_after_the_pin_keeps_the_low_risk_things(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    m = pin_fallback(skills, monkeypatch, "31.1", [(False, True)], (b"\0\0" * 800, 0.9))
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    failed = run(skills.call_tool("voice_result", {}, m))  # a near miss again: no second PIN fallback
    assert failed["ok"] is False and "confirmed by their PIN only" in failed["status"]
    info = skills.calls["31.1"]
    assert info.voice_person == "Alex" and info.verified_by == "pin" and "31.1" not in skills.checks
    assert run(skills.call_tool("house_control", {"request": "turn on the lights"}, m))["ok"] is False


def test_without_two_factor_the_pin_fallback_reaches_the_house(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch, voice_two_factor=[])
    sent = []

    async def ha_converse(info, request, home=""):
        sent.append(request)
        return {"ok": True, "result": "Done."}

    monkeypatch.setattr(skills.app, "ha_converse", ha_converse)
    m = pin_fallback(skills, monkeypatch, "32.1", [])
    assert run(skills.call_tool("house_control", {"request": "turn on the lights"}, m))["ok"]
    assert sent == ["turn on the lights"]


def test_handover_carries_how_the_caller_was_verified(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.route("0400000000", "33.1")
    first = skills.calls["33.1"]
    first.voice_person, first.pin_ok, first.verified_by = "Alex", True, "pin"
    assert skills.route("0400000000", "33.2", "house_control", "33.1") == "house_control"
    assert skills.calls["33.2"].verified_by == "pin"
    m = meta("33.2", "Turn on the lights", caller="0400000000")
    assert run(skills.call_tool("house_control", {"request": "turn on the lights"}, m))["ok"] is False


def test_a_failed_voice_check_stays_final_across_a_handover(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    voice_ready(skills, monkeypatch, [])
    skills.route("0400000000", "33.3")
    first = skills.calls["33.3"]
    first.voice_person, first.pin_ok, first.verified_by = "Alex", True, "pin"
    first.flags.append("voice_failed")  # the two-factor voice check after the PIN failed
    assert skills.route("0400000000", "33.4", "house_control", "33.3") == "house_control"
    assert "voice_failed" in skills.calls["33.4"].flags
    m = meta("33.4", "Turn on the lights", caller="0400000000")
    house = run(skills.call_tool("house_control", {"request": "turn on the lights"}, m))
    assert house["ok"] is False and "already failed" in house["error"], house
    again = run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    assert again["ok"] is False and "already failed" in again["error"], again
    assert "33.4" not in skills.checks


def test_no_voice_tools_without_the_tap(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    names = [t["name"] for t in skills.tools()]
    assert names == ["take_message", "read_messages", "house_control", "look_up", "announce", "shopping_list"]


def test_listening_finds_the_answer_after_the_prompt():
    async def go():
        lst = at.Listening("1.1", 500)
        loud, quiet = at.np.full(160, 4000, at.np.int16), at.np.zeros(160, at.np.int16)
        now = at.time.monotonic()
        assert await lst.answer(now, 3.5) == "not_said"  # nothing said to the caller yet
        t0 = at.time.monotonic()
        lst.heard += [(t0 + i * 0.02, loud) for i in range(50)]  # AVA speaks for a second
        lst.caller += [(t0 + 1.5 + i * 0.02, loud) for i in range(40)]  # the caller answers 0.5 s later
        lst.caller += [(t0 + 2.3 + i * 0.02, quiet) for i in range(5)]
        lst.caller += [(t0 + 3.3 + i * 0.02, loud) for i in range(40)]  # a 1 s pause, then the digits
        await asyncio.sleep(max(0, t0 + 5.0 - at.time.monotonic()))
        pcm, started = await lst.answer(now, 3.5)
        assert 0.4 < started < 0.6 and len(pcm) >= 80 * 320  # both halves, not cut at the pause
        lst.digits += [(at.time.monotonic(), d) for d in "2468#"]
        assert await lst.pin(now) == "2468"
    run(go())


def test_the_prompt_isnt_over_at_a_pause_between_words():
    """The challenge is said word by word: a one-second gap in AVA's speech isn't the end of the prompt."""
    async def go():
        lst = at.Listening("1.3", 500)
        loud = at.np.full(160, 4000, at.np.int16)
        t0 = at.time.monotonic()
        lst.heard += [(t0 + i * 0.02, loud) for i in range(25)]  # "golden," for half a second
        task = asyncio.create_task(lst.answer(t0, 3.5))
        await asyncio.sleep(0.8)
        lst.heard += [(t0 + 1.5 + i * 0.02, loud) for i in range(25)]  # a 1 s pause, then "tractor"
        lst.caller += [(t0 + 2.5 + i * 0.02, loud) for i in range(40)]  # the caller answers 0.5 s later
        pcm, started = await task
        assert 0.4 < started < 0.6 and len(pcm) >= 40 * 320
    run(go())


def test_a_filler_after_the_answer_isnt_the_end_of_the_prompt():
    """AVA says "One moment." while it works out its next step, after the caller has answered: the prompt is the
    long stretch of speech, so the answer before that filler still counts (a real call failed every check)."""
    async def go():
        lst = at.Listening("1.4", 500)
        loud = at.np.full(160, 4000, at.np.int16)
        t0 = at.time.monotonic() - 12
        lst.heard += [(t0 + i * 0.02, loud) for i in range(300)]  # the challenge: 6 s
        lst.caller += [(t0 + 6.5 + i * 0.02, loud) for i in range(100)]  # answered 0.5 s later, for 2 s
        lst.heard += [(t0 + 10.0 + i * 0.02, loud) for i in range(50)]  # then a 1 s filler
        pcm, started = await asyncio.wait_for(lst.answer(t0, 3.5), 1.0)
        assert 0.4 < started < 0.6 and len(pcm) >= 100 * 320
    run(go())


def test_the_answer_stops_where_ava_speaks_again():
    """A filler ("One moment.") straight after the answer: its echo on the caller's side isn't part of the answer."""
    async def go():
        lst = at.Listening("1.5", 500)
        loud = at.np.full(160, 4000, at.np.int16)
        t0 = at.time.monotonic() - 12
        lst.heard += [(t0 + i * 0.02, loud) for i in range(300)]  # the challenge: 6 s
        lst.caller += [(t0 + 6.5 + i * 0.02, loud) for i in range(100)]  # the answer, 2 s
        lst.heard += [(t0 + 8.8 + i * 0.02, loud) for i in range(50)]  # a filler 0.3 s later
        lst.caller += [(t0 + 8.9 + i * 0.02, loud) for i in range(50)]  # its echo, with no pause before it
        pcm, started = await asyncio.wait_for(lst.answer(t0, 3.5), 1.0)
        assert 0.4 < started < 0.6 and len(pcm) < 120 * 320  # the answer alone, not the echo
    run(go())


def test_fillers_longer_than_a_two_word_prompt_dont_hide_the_answer():
    async def go():
        for filler_before in (False, True):
            lst = at.Listening("1.6", 500)
            loud = at.np.full(160, 4000, at.np.int16)
            t0 = at.time.monotonic() - 14
            if filler_before:
                lst.heard += [(t0 + i * 0.02, loud) for i in range(75)]  # the end of an earlier filler, 1.5 s
            lst.heard += [(t0 + 3 + i * 0.02, loud) for i in range(100)]  # "Thanks. Now please say these two words: ...": 2 s
            lst.caller += [(t0 + 5.4 + i * 0.02, loud) for i in range(60)]  # answered 0.4 s later, for 1.2 s
            lst.heard += [(t0 + 8.0 + i * 0.02, loud) for i in range(80)]  # two fillers, 0.9 s apart
            lst.heard += [(t0 + 10.5 + i * 0.02, loud) for i in range(80)]
            pcm, started = await asyncio.wait_for(lst.answer(t0, 3.5), 1.0)
            assert 0.3 < started < 0.5 and 60 * 320 <= len(pcm) < 90 * 320
    run(go())


@pytest.mark.parametrize("tail", [0, 1.0])
def test_are_you_still_there_doesnt_restart_the_clock(tail):
    """A caller who says nothing until AVA asks again is late, also when the prompt ran on from a filler's tail."""
    async def go():
        lst = at.Listening("1.7", 500)
        loud = at.np.full(160, 4000, at.np.int16)
        t0 = at.time.monotonic() - 20
        lst.heard += [(t0 + i * 0.02, loud) for i in range(int(tail * 50))]
        lst.heard += [(t0 + 1.5 + i * 0.02, loud) for i in range(100)]  # the two words: 2 s, over at 3.5
        lst.heard += [(t0 + 13.0 + i * 0.02, loud) for i in range(75)]  # "Are you still there?"
        lst.caller += [(t0 + 15.0 + i * 0.02, loud) for i in range(60)]  # answered 0.5 s after that
        return await asyncio.wait_for(lst.answer(t0, 3.5), 1.0)

    heard = run(go())
    assert heard is None or heard[1] > 11


@pytest.mark.parametrize("verdict, expected", [((False, False), "voice check failed"), ((False, True), "PIN")])
def test_the_waiting_voice_result_gets_the_same_failed_result(tmp_path, monkeypatch, verdict, expected):
    skills, _ = skills_for(tmp_path, monkeypatch)
    seen = voice_ready(skills, monkeypatch, [verdict])
    monkeypatch.setattr(skills.app, "stt", PairStt("golden tractor"))
    skills.tap = FakeTap((b"\1\0" * 800, 0.9))
    skills.route("0400000000", "16.4")
    m = meta("16.4", caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    skills.calls["16.4"].voice_person, skills.calls["16.4"].verified_by = "Alex", ""  # from an earlier step
    inner = FakeListening.answer

    async def slow(self, since, within):
        await asyncio.sleep(0.01)
        return await inner(self, since, within)

    monkeypatch.setattr(FakeListening, "answer", slow)

    async def both():
        return await asyncio.gather(*[skills.call_tool("voice_result", {}, m) for _ in range(2)])

    one, two = run(both())
    assert one == two and expected in str(two) and "passed" not in str(two) and len(seen) == 1


def test_two_voice_results_at_once_check_the_answer_once(tmp_path, monkeypatch):
    """"golden" ... "tractor": AVA hears two turns and asks twice. One takes the answer, the other says where we are."""
    skills, _ = skills_for(tmp_path, monkeypatch)
    seen = voice_ready(skills, monkeypatch, [(True, True)])
    monkeypatch.setattr("voiceid.challenge_phrase", lambda rng=None: "golden tractor pink koala")
    skills.tap = FakeTap((b"\1\0" * 800, 0.9), "not_said", (b"\2\0" * 800, 0.9))
    skills.route("0400000000", "16.3")
    m = meta("16.3", caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    inner = FakeListening.answer

    async def slow(self, since, within):
        await asyncio.sleep(0.01)
        return await inner(self, since, within)

    monkeypatch.setattr(FakeListening, "answer", slow)

    async def both():
        return await asyncio.gather(*[skills.call_tool("voice_result", {}, m) for _ in range(2)])

    async def go():
        one, two = await both()
        assert one["speak"] == two["speak"] == "Thanks. Now please say these two words: pink koala." and not seen
        return await both()

    one, two = run(go())
    assert one["ok"] and one["status"] == two["status"] and "the caller is Alex" in two["status"]
    assert len(seen) == 1 and skills.tap.stopped == 1


def test_a_long_answer_stops_waiting_at_eight_seconds():
    async def go():
        lst = at.Listening("1.2", 500)
        loud = at.np.full(160, 4000, at.np.int16)
        t0 = at.time.monotonic() - 10
        lst.heard += [(t0 + i * 0.02, loud) for i in range(25)]
        lst.caller += [(t0 + 1.0 + i * 0.02, loud) for i in range(450)]  # 9 s of talk, no pause yet
        # 8 s after they started, the answer is taken without waiting for a pause, and none of it is lost
        pcm, started = await asyncio.wait_for(lst.answer(t0, 3.5), 1.0)
        assert 0.4 < started < 0.6 and len(pcm) == 450 * 320
    run(go())


def ended(skills, body):
    async def go():
        await skills.call_ended(body)
        await asyncio.sleep(0)  # the after-call message runs as a task
        await asyncio.gather(*[t for t in asyncio.all_tasks() if t is not asyncio.current_task()])
    run(go())


def fake_llm(skills, monkeypatch, args=None, fail=False):
    async def chat(messages, tools=None, max_tokens=None, tool_choice="auto"):
        if fail:
            raise RuntimeError("llm down")
        assert [t["function"]["name"] for t in tools] == ["take_message"] and tool_choice == "required"
        return {"tool_calls": [{"function": {"name": "take_message", "arguments": json.dumps(args)}}]}
    monkeypatch.setattr(skills.app.brain, "_chat", chat)


CHAT = [
    {"role": "assistant", "content": "Can I take a message?"},
    {"role": "user", "content": "Yes, I'm Alex Taylor."},
    {"role": "user", "content": "Ask Sam to call me back about Saturday."},
    {"role": "assistant", "content": "I've noted that for Sam."},
]


def test_after_the_call_the_model_fills_in_a_missed_message(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    fake_llm(skills, monkeypatch, {"caller_name": "Alex Taylor", "for_person": "Sam",
                                   "message": "Ask Sam to call me back about Saturday."})
    skills.route("0491570156", "12.1")
    ended(skills, {"call_id": "12.1:a", "outcome": "completed", "transcript": CHAT})
    saved = skills.app.store.list_messages()
    assert len(saved) == 1 and saved[0]["caller_name"] == "Alex Taylor" and saved[0]["for_person"] == "Sam"
    call = skills.app.store.get_call("12.1")
    assert call["outcome"] == "message" and call["target_name"] == "Sam"  # the dashboard row shows the message

    fake_llm(skills, monkeypatch, {"caller_name": "Alex Taylor", "message": "Ask Sam to call me back about Saturday."})
    skills.route("0491570158", "12.3")
    ended(skills, {"call_id": "12.3:a", "outcome": "completed", "transcript": CHAT})
    assert skills.app.store.list_messages()[0]["for_person"] == "Sam"  # the only person named on the call

    fake_llm(skills, monkeypatch, {"caller_name": "Jordan Lee", "message": "Buy shares now."})  # guards still apply
    skills.route("0491570157", "12.2")
    ended(skills, {"call_id": "12.2:a", "outcome": "completed", "transcript": CHAT})
    assert skills.app.store.list_messages()[0]["message"].startswith("(Not confirmed")


def test_the_after_call_message_waits_for_live_calls(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    asked = []

    async def chat(messages, tools=None, max_tokens=None, tool_choice="auto"):
        asked.append(set(skills.calls))
        return {}
    monkeypatch.setattr(skills.app.brain, "_chat", chat)
    monkeypatch.setattr(at.asyncio, "sleep", _fast_sleep)
    skills.route("0491570156", "14.1")
    skills.route("0491570157", "14.2")  # another AVA call is still talking
    async def go():
        await skills.call_ended({"call_id": "14.1:a", "outcome": "completed", "transcript": CHAT})
        await _real_sleep(0.05)
        assert asked == []
        await skills.call_ended({"call_id": "14.2:a", "outcome": "completed", "transcript": []})
        for _ in range(50):
            await _real_sleep(0.01)
    run(go())
    assert asked == [set()]


_real_sleep = asyncio.sleep


async def _fast_sleep(seconds, *a):
    await _real_sleep(0.001)


def test_a_message_the_model_never_saved_is_kept_unconfirmed(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    fake_llm(skills, monkeypatch, fail=True)
    skills.route("0491570156", "11.1")
    ended(skills, {"call_id": "11.1:a", "outcome": "completed", "transcript": [
        {"role": "assistant", "content": "Can I take a message?"},
        {"role": "user", "content": "Yes, I'm Alex Taylor."},
        {"role": "user", "content": "Ask Sam to call me back about Saturday."},
        {"role": "assistant", "content": "I've noted that for Sam."},
    ]})
    saved = skills.app.store.list_messages()
    assert len(saved) == 1 and saved[0]["message"].startswith("(Not confirmed")
    assert "call me back about Saturday" in saved[0]["message"]

    skills.route("0491570156", "11.2")  # a saved message, or a call with no message talk: nothing extra
    run(skills.call_tool("take_message", {"caller_name": "Alex Taylor", "message": "Call me back."},
                         meta("11.2", "I'm Alex Taylor.", "Call me back.")))
    ended(skills, {"call_id": "11.2:a", "transcript": [{"role": "user", "content": "Leave a message: call me back."}]})
    skills.route("0491570156", "11.3")
    ended(skills, {"call_id": "11.3:a", "transcript": [{"role": "user", "content": "What time do you open today?"}]})
    assert len(skills.app.store.list_messages()) == 2


def test_only_the_caller_asking_to_leave_a_message_keeps_one(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    fake_llm(skills, monkeypatch, fail=True)
    skills.route("0400000000", "19.1")  # the AI offers a message, the caller wants to hear theirs
    ended(skills, {"call_id": "19.1:a", "transcript": [
        {"role": "assistant", "content": "Hi, would you like to leave a message?"},
        {"role": "user", "content": "No thanks. Can I hear my messages?"},
        {"role": "assistant", "content": "I'll need to check it's you first."}]})
    skills.route("0400000000", "19.2")
    ended(skills, {"call_id": "19.2:a", "transcript": [
        {"role": "user", "content": "Is Sam home? Let me know when the parcel comes."}]})
    assert skills.app.store.list_messages() == []
    skills.route("0400000000", "19.3")
    ended(skills, {"call_id": "19.3:a", "transcript": [
        {"role": "user", "content": "Can I leave a message for Sam about the parcel?"}]})
    assert len(skills.app.store.list_messages()) == 1
    assert at.CALLER_LEAVES_MESSAGE.search("Please tell Sam that I'm running late")
    assert not at.CALLER_LEAVES_MESSAGE.search("Can you tell me if Sam is home?")


def test_status_shows_the_skills_server(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.skills = skills
    skills.cfg["skills_port"] = 8097
    skills.route("0491570156", "13.1")
    assert skills.app.skills_status() == {"port": 8097, "ava_calls_open": 1, "voice_and_pin": "off"}
    skills.tap = at.AriTap(skills.cfg, "secret")
    assert skills.app.skills_status()["voice_and_pin"] == "disconnected"
    skills.app.skills = None
    assert skills.app.skills_status() is None


def test_a_call_that_skipped_routing_is_still_logged_and_kept(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    fake_llm(skills, monkeypatch, fail=True)
    body = {"call_id": "15.1:a", "caller_number": "0491570156", "outcome": "completed", "transcript": [
        {"role": "assistant", "content": "Sorry, they're not answering. Can I take a message?"},
        {"role": "user", "content": "Could you ask them to call me back about Saturday?"}]}
    ended(skills, body)
    assert skills.app.store.get_call("15.1")["status"] == "done"
    assert skills.app.store.list_messages()[0]["message"].startswith("(Not confirmed")
    ended(skills, body)  # the same webhook again: nothing twice
    assert len(skills.app.store.list_messages()) == 1


def test_handover_to_the_concierge_is_only_for_the_household(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.store.set_numbers("allow", ["0491570100"])
    # House phones may always be handed over.
    assert skills.route("103", "20.1", mode="internal") == "household_internal"
    assert skills.route("103", "20.2", "concierge", "20.1") == "concierge"
    assert skills.route("104", "20.3", "house_control", mode="internal") == "house_control"
    # An unknown caller asking for house control keeps their normal Agent.
    assert skills.route("0491570156", "20.4") == "receptionist_screen"
    assert skills.route("0491570156", "20.5", "house_control", "20.4") == "receptionist_screen"
    # Allowlisted but not verified: no handover either.
    assert skills.route("0491570100", "20.6") == "receptionist"
    assert skills.route("0491570100", "20.7", "concierge", "20.6") == "receptionist"
    # Only the two handover Agents can be asked for.
    skills.calls["20.6"].voice_person = "Alex"
    assert skills.route("0491570100", "20.8", "household_internal", "20.6") == "receptionist"


def test_handover_carries_the_verification_to_the_new_leg(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    asked = []

    async def ha_converse(info, request, home=""):
        asked.append(request)
        return {"ok": True, "result": "Done."}

    monkeypatch.setattr(skills.app, "ha_converse", ha_converse)
    skills.app.store.set_numbers("allow", ["0491570100"])
    skills.route("0491570100", "21.1")
    first = skills.calls["21.1"]
    first.voice_person, first.pin_ok = "Alex", True  # passed voice ID and the PIN on the receptionist leg
    # AVA's end-of-call webhook for the first leg can land before the handover's route lookup.
    run(skills.call_ended({"call_id": "21.1", "outcome": "transferred", "transfer_target": "the concierge"}))
    assert skills.route("0491570100", "21.2", "concierge", "21.1") == "concierge"
    m = meta("21.2", "Turn on the porch light please", caller="0491570100")
    assert run(skills.call_tool("house_control", {"request": "turn on the porch light"}, m))["ok"] is True
    assert asked == ["turn on the porch light"]  # no second PIN: it was carried over
    # ... and on to house control from the concierge leg.
    assert skills.route("0491570100", "21.3", "house_control", "21.2") == "house_control"
    assert skills.calls["21.3"].voice_person == "Alex" and skills.calls["21.3"].pin_ok
    # Back to reception: the usual Agent, still verified.
    assert skills.route("0491570100", "21.4", "reception", "21.3") == "receptionist"
    assert skills.calls["21.4"].voice_person == "Alex"
    assert skills.route("0491570156", "21.5", "reception", "21.3") == "receptionist_screen"
    assert skills.calls["21.5"].voice_person == ""


def test_a_forged_handover_from_another_callers_call_is_refused(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.route("0491570100", "22.1")
    skills.calls["22.1"].voice_person = "Alex"  # someone else's verified call
    assert skills.route("0491570156", "22.2", "concierge", "22.1") == "receptionist_screen"
    assert skills.calls["22.2"].voice_person == ""
    refused = run(skills.call_tool("look_up", {"topic": "who_is_home"}, meta("22.2")))
    assert refused["ok"] is False
    # Too old: a verified call from long ago doesn't count.
    skills.calls["22.1"].created -= at.HANDOFF_WITHIN + 1
    assert skills.route("0491570100", "22.3", "concierge", "22.1") == "receptionist_screen"


def test_announce_and_shopping_list_follow_the_look_up_rule(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.ha_token = "fake-token"
    items = ["Milk", "Bread"]
    posts = []

    async def get(path):
        return [{"entity_id": "todo.chores", "attributes": {"friendly_name": "Chores"}},
                {"entity_id": "todo.groceries", "attributes": {"friendly_name": "Shopping"}}]

    async def post(path, payload, home=""):
        posts.append((path, payload))
        if path.startswith("/api/services/todo/get_items"):
            return {"service_response": {payload["entity_id"]: {"items": [{"summary": i} for i in items]}}}
        return []

    skills.app._ha_get, skills.app._ha_post = get, post
    names = [t["name"] for t in skills.tools()]
    assert "announce" in names and "shopping_list" in names
    skills.route("0491570156", "23.1")
    m = meta("23.1")
    assert run(skills.call_tool("announce", {"message": "Dinner's ready"}, m))["ok"] is False
    assert run(skills.call_tool("shopping_list", {"action": "read"}, m))["ok"] is False
    assert posts == []

    skills.route("103", "23.2", mode="internal")
    h = meta("23.2", caller="103")
    assert run(skills.call_tool("announce", {"message": "  "}, h))["ok"] is False
    assert run(skills.call_tool("announce", {"message": "x" * (at.ANNOUNCE_MAX + 1)}, h))["ok"] is False
    said = run(skills.call_tool("announce", {"message": "Dinner's ready", "where": "games room"}, h))
    assert said["ok"] is True
    path, data = posts[-1]
    assert path.startswith("/api/events/") and data["stage"] == "announce" and data["where"] == "games room"

    read = run(skills.call_tool("shopping_list", {"action": "read"}, h))
    assert read["result"] == "On the shopping list: Milk and Bread."
    assert posts[-1][1]["entity_id"] == "todo.groceries"  # the list named "shopping"
    assert run(skills.call_tool("shopping_list", {"action": "add", "item": "eggs"}, h))["ok"] is True
    assert posts[-1] == ("/api/services/todo/add_item", {"entity_id": "todo.groceries", "item": "eggs"})
    assert run(skills.call_tool("shopping_list", {"action": "remove", "item": "milk"}, h))["ok"] is True
    assert posts[-1] == ("/api/services/todo/remove_item", {"entity_id": "todo.groceries", "item": "Milk"})
    assert run(skills.call_tool("shopping_list", {"action": "remove", "item": "cheese"}, h))["ok"] is False
    assert run(skills.call_tool("shopping_list", {"action": "add"}, h))["ok"] is False
    items[:] = [f"thing {n}" for n in range(12)]
    assert run(skills.call_tool("shopping_list", {"action": "read"}, h))["result"].endswith("and 2 more.")


def test_the_concierge_briefing_is_only_for_the_household(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.ha_token = "fake-token"

    async def weather(when, days):
        return "Today, sunny, with a top of 24 and a low of 12 degrees."

    async def calendar(when, days):
        return "Today: Recycling bin."

    monkeypatch.setattr(skills.app, "weather", weather)
    monkeypatch.setattr(skills.app, "calendar", calendar)
    skills.route("103", "24.1", mode="internal")
    assert run(skills.briefing("24.1:9a")) == ("Today, sunny, with a top of 24 and a low of 12 degrees. "
                                               "Today: Recycling bin. There are no new messages.")
    skills.route("0491570156", "24.2")
    assert run(skills.briefing("24.2")) == ""  # not verified: nothing about the house
    assert run(skills.briefing("24.9")) == ""  # no such call

    async def slow(when, days):
        raise TimeoutError

    monkeypatch.setattr(skills.app, "weather", slow)
    skills.calls["24.2"].voice_person = "Alex"
    assert run(skills.briefing("24.2")) == "Today: Recycling bin. There are no new messages."


def test_a_house_phone_needs_the_internal_route_as_well_as_its_number(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    # An outside call whose caller ID matches an extension (spoofed, or the name copied into the number).
    assert skills.route("103", "30.1") == "receptionist_screen"
    assert skills.route("103", "30.2", mode="outside") == "receptionist_screen"
    assert skills.route("103", "30.3", "house_control") == "receptionist_screen"
    assert skills.route("0491570156", "30.4", mode="internal") == "receptionist_screen"  # not a house number
    assert skills.route("103", "30.5", mode="internal") == "household_internal"
    # A call AVA never routed is never a house phone, whatever caller number its metadata carries.
    info = skills.info_for({"call_id": "30.6:ab", "caller_number": "103"})
    assert info.mode == "outside"
    # A handover from a real house-phone leg keeps it internal (the new leg may not carry the route).
    assert skills.route("103", "30.7", "concierge", "30.5") == "concierge"
    assert skills.route("103", "30.8", "concierge", "30.1") == "receptionist_screen"


def test_voice_check_audio_only_from_the_pbx():
    sink = []
    rtp = at._Rtp(sink, {"192.0.2.28"})
    packet = bytes([0x80, 0]) + bytes(10) + b"\xff" * 160
    rtp.datagram_received(packet, ("192.0.2.99", 5000))  # another LAN host injecting audio
    assert sink == []
    rtp.datagram_received(packet, ("::ffff:192.0.2.28", 5000))
    assert len(sink) == 1


def test_voice_check_audio_also_from_the_pbxs_other_addresses(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.cfg.update(ari_url="http://192.0.2.28:8088/ari", skills_rtp_sources=["198.51.100.1", "no-such-host.invalid"])
    sources = run(at.AriTap(skills.cfg, "secret").pbx_addresses())
    assert sources == {"192.0.2.28", "198.51.100.1"}
    sink = []
    rtp = at._Rtp(sink, sources)
    packet = bytes([0x80, 0]) + bytes(10) + b"\xff" * 160
    rtp.datagram_received(packet, ("198.51.100.1", 5000))  # the PBX's tunnel address
    rtp.datagram_received(packet, ("198.51.100.2", 5000))  # anyone else
    assert len(sink) == 1 and rtp.dropped == 1


def test_a_lockout_reached_during_the_pin_stops_the_check(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    voice_ready(skills, monkeypatch, [(True, True)])
    import voiceid
    compared = []
    monkeypatch.setattr(voiceid, "check_pin", lambda pin, stored: compared.append(pin) or True)
    skills.tap = FakeTap((b"\0\0" * 800, 0.9), "2468")
    skills.route("0491570156", "31.1")
    m = meta("31.1", "It's Alex, read my messages please.")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    run(skills.call_tool("voice_result", {}, m))
    assert run(skills.call_tool("read_messages", {}, m))["ok"]  # the PIN is asked for
    # Meanwhile other calls used up Alex's PIN tries.
    monkeypatch.setattr(type(skills.app.voice), "locked", lambda self, p, k, info=None: k == "pin")
    result = run(skills.call_tool("pin_result", {}, m))
    assert result["ok"] is False and "too many" in result["error"] and compared == []
    assert "31.1" not in skills.checks and skills.tap.stopped == 2  # the voice check's listener, then the PIN's


def test_caller_numbers_are_masked_in_the_log(tmp_path, monkeypatch, caplog):
    skills, _ = skills_for(tmp_path, monkeypatch)
    caplog.set_level("INFO")
    skills.route("0400000000", "32.1")
    skills.route("0400000000", "32.2", "concierge", "32.1")
    assert "0400000000" not in caplog.text and "***000" in caplog.text


def test_route_refuses_parameters_smuggled_in_the_caller_id(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    auth = {"Authorization": f"Bearer {TOKEN}"}

    async def go():
        async with TestClient(TestServer(skills.web_app())) as client:
            async def ask(qs):
                return await (await client.get("/ava/route?" + qs, headers=auth)).text()

            # A dialplan that pastes the caller ID in raw: "103&mode=internal" puts a second mode first.
            got = [await ask("caller=103&mode=internal&uid=33.1&mode=outside"),
                   await ask("caller=103&agent=house_control&from_uid=33.0&uid=33.2&mode=outside"),
                   await ask("caller=103%26mode%3Dinternal&uid=33.3&mode=internal"),
                   await ask("caller=103&uid=33.4&uid=33.9&mode=internal")]
            ok = await ask("caller=%2B61400000000&uid=33.5&mode=outside")
            return got, ok

    got, ok = run(go())
    assert got[:3] == ["receptionist_screen"] * 3 and got[3] == "messages_only"
    assert ok == "receptionist_screen"
    assert all(skills.calls[u].mode == "outside" for u in ("33.1", "33.2", "33.3"))
    assert not any(f.startswith("handoff:") for f in skills.calls["33.2"].flags)  # refused


@pytest.mark.parametrize("on, notice", [(True, "Calls may be recorded."), (False, "")])
def test_the_recording_notice_for_avas_greeting_follows_the_switch(tmp_path, monkeypatch, on, notice):
    skills, _ = skills_for(tmp_path, monkeypatch, record_calls=on)
    skills.route("0400000000", "80.1", switches=True)
    skills.route("0400000000", "80.2")  # a dialplan that never records
    skills.route("103", "80.3", mode="internal", switches=True)

    async def ask(uid):
        async with TestClient(TestServer(skills.web_app()), headers={"Authorization": f"Bearer {TOKEN}"}) as client:
            return (await (await client.get(f"/ava/briefing?uid={uid}:a")).json())["recording_notice"]

    assert [run(ask(uid)) for uid in ("80.1", "80.2", "80.3", "80.9")] == [notice, "", "", ""]


def test_the_answering_and_recording_switches_reach_the_dialplan(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    app, cfg = skills.app, skills.cfg
    app.store.set_numbers("block", ["0491570199"])
    cfg["record_calls"], cfg["answering_outside"] = True, True
    n = iter(range(1, 50))

    def ask(caller="0491570156", mode="outside", **kw):
        uid = f"70.{next(n)}"
        return uid, skills.route(caller, uid, mode=mode, switches=True, **kw)

    first, got = ask()
    assert got == "receptionist_screen:record" and skills.calls[first].recorded
    assert ask("103", "internal")[1] == "household_internal"  # house phones are never recorded
    assert ask(agent="concierge", from_uid=first)[1] == "receptionist_screen"  # a later leg: already recorded
    assert ask("0491570199")[1] == "block"
    assert skills.route("0491570156", "70.90", mode="outside") == "receptionist_screen"  # an older dialplan
    cfg["record_calls"] = False
    assert ask()[1] == "receptionist_screen"

    cfg["answering_outside"], cfg["max_calls_per_hour"] = False, 1
    busy = app.busy()
    for _ in range(3):  # however often they ring, the house phones ring
        uid, got = ask("0491570157")
        assert got == "house" and uid not in skills.calls
        assert app.store.get_call(uid)["outcome"] == "fallback"
    assert app.busy() == busy
    assert ask("0491570199")[1] == "block"
    assert ask("103", "internal")[1] == "household_internal"
    assert ask(agent="reception", from_uid=first)[1] != "house"  # already talking: no ringing mid-call
    assert skills.route("0491570158", "70.91", mode="outside") == "receptionist_screen"  # an older dialplan


def test_do_not_disturb_takes_a_message_but_lets_the_family_through(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch, do_not_disturb=["alex"])
    app = skills.app
    app.store.set_numbers("allow", ["0491570100"])
    skills.route("0491570157", "90.1", mode="outside")
    skills.route("0491570100", "90.2", mode="outside")
    skills.route("104", "90.3", mode="internal")
    skills.route("0491570158", "90.4", mode="outside")
    skills.calls["90.4"].voice_person = "Sam"

    async def go():
        async with TestClient(TestServer(skills.web_app())) as client:
            async def ask(uid, ext="103"):
                r = await client.get("/ava/ring", params={"uid": uid, "ext": ext},
                                     headers={"Authorization": f"Bearer {TOKEN}"})
                return await r.text()

            assert (await client.get("/ava/ring", params={"uid": "90.1", "ext": "103"})).status == 401
            assert await ask("90.1") == await ask("90.1:abc") == "message"
            assert await ask("90.1", "104") == await ask("90.1", "101") == await ask("90.1", "") == "ring"
            assert [await ask(uid) for uid in ("90.2", "90.3", "90.4", "99.9", "")] == ["ring"] * 5

    run(go())
    assert not skills.calls["90.1"].flags  # nothing suspicious about this caller
    guard, stranger = app.guard, skills.calls["90.1"]
    assert "Alex can't come to the phone" in guard.dial_refusal(stranger, "103", "PJSIP/103@nec-sl2100")
    assert guard.dial_refusal(skills.calls["90.2"], "103", "PJSIP/103@nec-sl2100") == ""


def test_do_not_disturb_setting_takes_people_in_the_directory(tmp_path, monkeypatch):
    from attendant_store import check_settings

    app = skills_for(tmp_path, monkeypatch)[0].app
    app.apply_settings(check_settings({"do_not_disturb": ["Alex", "Alex"]}))
    assert app.settings()["do_not_disturb"] == ["Alex"]
    with pytest.raises(ValueError, match="Robin"):
        app.apply_settings(check_settings({"do_not_disturb": ["Alex", "Robin"]}))
    app.apply_settings(check_settings({"directory": {"104": "Sam"}}))
    app.apply_settings(check_settings({"do_not_disturb": ["Alex", "Sam"]}))  # Alex left the directory since
    app.apply_settings(check_settings({"do_not_disturb": []}))
    assert app.cfg["do_not_disturb"] == []
    # Somebody who has it on and has left the directory mustn't keep the attendant from starting.
    app.store.save_settings({"do_not_disturb": ["Alex"], "directory": {"104": "Sam"}})
    assert skills_for(tmp_path, monkeypatch)[0].app.settings()["do_not_disturb"] == ["Alex"]
    for bad in ("Alex", [1], [""], ["x"] * 51):
        with pytest.raises(ValueError):
            check_settings({"do_not_disturb": bad})


def abusive_call(skills, uid, caller, said=("Fuck you",) * 3, **over):
    skills.route(caller, uid, mode="outside")
    for key, value in over.items():
        setattr(skills.calls[uid], key, value)
    run(skills.call_ended({"call_id": f"{uid}:a", "outcome": "caller_hangup",
                           "transcript": [{"role": "user", "content": text} for text in said]}))


def test_an_abusive_caller_is_refused_for_a_day(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    app, rude = skills.app, "0491570157"
    abusive_call(skills, "80.1", rude)
    assert "nuisance" in app.store.get_call("80.1")["flags"]
    assert skills.route(rude, "80.2", mode="outside") == "block"
    assert "blocked:nuisance" in skills.calls["80.2"].flags
    app.cfg["answering_outside"] = False  # the house phones don't ring for them either
    assert skills.route(rude, "80.5", mode="outside", switches=True) == "block"
    assert skills.route("0491570158", "80.3", mode="outside") == "receptionist_screen"  # nobody else
    now = at.time.time()
    monkeypatch.setattr(at.time, "time", lambda: now + 24 * 3600 + 60)
    assert skills.route(rude, "80.4", mode="outside") == "receptionist_screen"


def test_the_household_is_never_refused_for_abuse(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    app = skills.app
    app.store.set_numbers("allow", ["0491570100"])
    abusive_call(skills, "81.1", "0491570100")  # allowlisted, or someone faking that number
    abusive_call(skills, "81.2", "")  # withheld: all of them would be refused
    abusive_call(skills, "81.3", "0491570101", voice_person="Alex")
    abusive_call(skills, "81.4", "0491570102", said=("Fuck you", "Sorry, is Alex there?"))  # once isn't enough
    abusive_call(skills, "81.5", "0491570103", said=("Please call the police", "I'll kill you, he said",
                                                     "He said he'd kill you all", "He'll hurt you too"))
    abusive_call(skills, "81.9", "0491570106", said=("He'll kill her", "He'll hurt your son", "He'll kill everyone"))
    # Abusive before an unanswered transfer, then an emergency on the same call.
    skills.route("0491570107", "81.10", mode="outside")
    said = [{"role": "user", "content": "Fuck you"}] * 3
    run(skills.call_ended({"call_id": "81.10:a", "outcome": "transferred", "transcript": said}))
    assert "0491570107" in app.guard.nuisance
    run(skills.call_ended({"call_id": "81.10:b", "outcome": "caller_hangup", "caller_number": "0491570107",
                           "transcript": [{"role": "user", "content": "Call the police"}]}))
    assert app.guard.nuisance == {}
    app.cfg["nuisance_hours"] = 0
    abusive_call(skills, "81.6", "0491570104")
    assert app.guard.nuisance == {}
    app.cfg["nuisance_hours"] = 24
    abusive_call(skills, "81.7", "0491570105")
    app.store.set_numbers("allow", ["0491570105"])  # let back in from the dashboard
    assert skills.route("0491570105", "81.8", mode="outside") != "block"


def test_a_waiting_voice_setup_ignores_the_switches(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.store.set_numbers("allow", ["0491570100"])
    monkeypatch.setattr(skills.app.voice, "waiting", lambda: True)
    skills.cfg["record_calls"], skills.cfg["answering_outside"] = True, True
    assert skills.route("0491570100", "72.1", mode="outside", switches=True) == "voice_setup"
    skills.cfg["answering_outside"] = False
    assert skills.route("0491570100", "72.2", mode="outside", switches=True) == "voice_setup"


def test_a_refused_message_gives_words_to_say_and_no_household_names(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.route("0491570156", "73.1", mode="outside")
    said = ("My name is Alex Taylor.", "I'm running late")

    def ask(name, message, person="Sam"):
        got = run(skills.call_tool("take_message", {"caller_name": name, "message": message, "for_person": person},
                                   meta("73.1", *said)))
        assert got["ok"] is False
        return got

    name_first, message_first = skills.cfg["ask_name_prompt"], skills.cfg["ask_message_prompt"]
    assert ask("unknown", "I'm running late")["say"] == name_first
    assert ask("Jordan Lee", "I'm running late")["say"] == name_first
    assert ask("Alex Taylor", "sell the boat tomorrow")["say"] == message_first
    wrong = ask("Alex Taylor", "I'm running late", "Morgan")
    assert wrong["say"] == "Who is the message for?" and "Sam" not in str(wrong)
    skills.cfg["ask_name_prompt"] = ""  # an empty prompt is off
    assert "say" not in ask("unknown", "I'm running late")


def test_a_message_that_could_not_be_saved_is_not_called_saved(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.route("0491570156", "74.1", mode="outside")
    args = {"caller_name": "Alex Taylor", "message": "I'm running late", "for_person": "Sam"}
    ask = lambda: run(skills.call_tool("take_message", args, meta("74.1", "It's Alex Taylor.", "I'm running late")))
    real = skills.app._append, skills.app._store
    monkeypatch.setattr(skills.app, "_append", lambda *a: False)
    monkeypatch.setattr(skills.app, "_store", lambda *a, **k: None)
    lost = ask()
    assert lost["ok"] is False and lost["say"] == at.MESSAGE_LOST
    assert not skills.calls["74.1"].message_for  # so the end of the call still keeps the caller's words
    monkeypatch.setattr(skills.app, "_append", real[0])  # the disk has room again: the second try is kept
    monkeypatch.setattr(skills.app, "_store", real[1])
    again = ask()
    assert again["ok"] is True and "note" not in again


def test_no_storage_set_up_is_not_a_lost_message(tmp_path, monkeypatch):
    skills, events = skills_for(tmp_path, monkeypatch, messages_file="", db_file="")
    skills.route("0491570156", "75.1", mode="outside")
    got = run(skills.call_tool("take_message", {"caller_name": "Alex Taylor", "message": "I'm running late"},
                               meta("75.1", "It's Alex Taylor.", "I'm running late")))
    assert got["ok"] is True and [e[0] for e in events].count("message") == 1


def test_route_takes_the_switches_parameter(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.cfg["answering_outside"] = False

    async def go():
        async with TestClient(TestServer(skills.web_app())) as client:
            async def ask(qs):
                return await (await client.get("/ava/route?" + qs, headers={"Authorization": f"Bearer {TOKEN}"})).text()

            return [await ask("caller=0491570156&uid=71.1&mode=outside&switches=1"),
                    await ask("caller=0491570156&uid=71.2&mode=outside"),
                    await ask("caller=103&mode=internal&uid=71.3&mode=outside&switches=1")]

    assert run(go()) == ["house", "receptionist_screen", "house"]


def test_only_calls_ava_is_talking_to_count_as_busy(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.store.set_numbers("block", ["0491570199"])
    skills.app.store.set_numbers("allow", ["0491570100"])
    monkeypatch.setattr(skills.app.voice, "waiting", lambda: True)
    assert skills.route("0491570199", "34.1") == "block"  # hung up by the dialplan: no webhook comes
    assert skills.route("0491570100", "34.2") == "voice_setup"  # answered here (AudioSocket), not by AVA
    assert skills.app.busy() == 0
    skills.route("0491570156", "34.3")
    assert skills.app.busy() == 1
    run(skills.call_ended({"call_id": "34.3:a", "outcome": "completed", "transcript": []}))
    assert skills.app.busy() == 0


def test_dropped_voice_check_audio_is_logged_but_not_for_every_packet(caplog):
    rtp = at._Rtp([], {"192.0.2.28"})
    packet = bytes([0x80, 0]) + bytes(10) + b"\xff" * 160
    for _ in range(50):
        rtp.datagram_received(packet, ("192.0.2.99", 5000))
    dropped = [r for r in caplog.records if "192.0.2.99" in r.getMessage()]
    assert len(dropped) == 1 and rtp.dropped == 50


class PairStt:
    """Hears the given texts, one per answer; None: it fails."""

    def __init__(self, *texts):
        self.texts = list(texts)

    async def transcribe_detail(self, pcm8k):
        text = self.texts.pop(0)
        if text is None:
            raise RuntimeError("speech recognition is down")
        return text, False


def voice_check(tmp_path, monkeypatch, uid, answers, texts, verdict):
    """Alex is asked for "golden teapot pink koala"; returns (each reply, what was judged, skills)."""
    skills, _ = skills_for(tmp_path, monkeypatch)
    voice_ready(skills, monkeypatch, [])
    judged = []

    async def judge(app, info, person, phrase, text, utt, started, late, round_no=None):
        judged.append((phrase, text, utt, late))
        return verdict

    monkeypatch.setattr(at, "judge_voice", judge)
    monkeypatch.setattr("voiceid.challenge_phrase", lambda rng=None: "golden teapot pink koala")
    monkeypatch.setattr(skills.app, "stt", PairStt(*texts))
    skills.tap = FakeTap(*answers)
    skills.route("0400000000", uid)
    m = meta(uid, caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    return [run(skills.call_tool("voice_result", {}, m)) for _ in answers], judged, skills


@pytest.mark.parametrize("instead", ["hold him tight thought", "Sorry, can you repeat that please?", ""])
def test_a_misheard_pair_is_asked_again_with_other_words(tmp_path, monkeypatch, instead):
    a, b, c = b"\1\0" * 800, b"\2\0" * 800, b"\3\0" * 800
    monkeypatch.setattr("voiceid.other_pair", lambda used, rng=None: ["blue", "rocket"])
    replies, judged, _ = voice_check(tmp_path, monkeypatch, "30.1", [(a, 5.0), (b, 0.9), (c, 0.8)],
                                     [instead, "Blue rocket.", "Pink koala."], (True, True))
    assert replies[0]["speak"] == "Let's try two different words: blue rocket."
    assert "then call voice_result" in replies[0]["next"]  # AVA runs the step this names
    assert replies[1]["speak"] == "Thanks. Now please say these two words: pink koala."
    assert replies[2]["ok"]
    # the misheard answer is left out altogether: its sound, its words and its late start
    assert judged == [("blue rocket pink koala", "Blue rocket. Pink koala.", b + c, False)]


def test_other_words_are_offered_twice_at_most(tmp_path, monkeypatch):
    answers = [(b"\1\0" * 800, 0.9)] * 3
    replies, judged, skills = voice_check(tmp_path, monkeypatch, "30.2", answers, ["no"] * 3, (False, False))
    assert [r.get("speak", "").startswith("Let's try two different") for r in replies] == [True, True, False]
    # the third wrong pair ends the check there and then: no more pairs, no second go
    assert len(judged) == 1 and replies[2]["speak"] == at.NOT_CONFIRMED and "30.2" not in skills.checks
    assert not skills.calls["30.2"].voice_person


def test_a_later_answer_cannot_make_up_for_a_wrong_pair(tmp_path, monkeypatch):
    texts = ["no", "no", "hmm"]
    monkeypatch.setattr("voiceid.other_pair", lambda used, rng=None: ["blue", "rocket"])
    _, judged, _ = voice_check(tmp_path, monkeypatch, "30.3", [(b"\1\0" * 800, 0.9)] * 3, texts, (False, False))
    assert [(phrase, text) for phrase, text, _, _ in judged] == [("blue rocket pink koala", "hmm")]


def test_words_already_replaced_never_come_back(tmp_path, monkeypatch):
    import voiceid
    real, seen = voiceid.other_pair, []
    monkeypatch.setattr(voiceid, "other_pair", lambda used, rng=None: seen.append(list(used)) or real(used))
    voice_check(tmp_path, monkeypatch, "30.4", [(b"\1\0" * 800, 0.9)] * 2, ["no", "no"], (False, False))
    assert "golden teapot pink koala".split() == seen[1][:4] and len(seen[1]) == 6


def test_no_other_words_when_speech_recognition_fails(tmp_path, monkeypatch):
    replies, judged, _ = voice_check(tmp_path, monkeypatch, "30.5", [(b"\1\0" * 800, 0.9)] * 2, [], (False, False))
    assert replies[0]["speak"].startswith("Thanks. Now") and judged[0][1] == ""


def test_one_speech_recognition_error_is_not_wrong_words(tmp_path, monkeypatch):
    _, judged, _ = voice_check(tmp_path, monkeypatch, "30.6", [(b"\1\0" * 800, 0.9)] * 2, [None, "Pink koala."],
                               (False, False))
    assert judged[0][1] == ""  # judged as nothing heard, which doesn't count towards the lockout


def test_other_words_are_new_ones():
    import voiceid
    used = "golden teapot pink koala blue rocket".split()
    for _ in range(200):
        colour, thing = voiceid.other_pair(used)
        assert colour in voiceid.COLOURS and thing in voiceid.THINGS and not {colour, thing} & set(used)


def test_speech_recognition_failing_is_not_a_wrong_answer(tmp_path, monkeypatch):
    replies, _, skills = voice_check(tmp_path, monkeypatch, "30.5", [(b"\1\0" * 800, 0.9)] * 2, [None, None],
                                     (False, False))
    assert replies[1]["speak"].startswith("Let's try different words")
    assert "voice_failed" not in skills.calls["30.5"].flags


def asks(tmp_path, monkeypatch, uid, number="0400000000", verdicts=((True, True),), answers=()):
    """A caller who hasn't said who they are; returns (skills, a function that calls a tool)."""
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.store.set_numbers("allow", ["0400000000"])
    skills.route(number, uid)
    voice_ready(skills, monkeypatch, list(verdicts))
    monkeypatch.setattr(skills.app.store, "pin_hash", lambda person: "hash")
    monkeypatch.setattr("voiceid.check_pin", lambda pin, stored: pin == "2468")
    monkeypatch.setattr(skills.app, "messages_for",
                        lambda person: [{"id": 1, "from": "Sam", "message": f"for {person}"}])
    skills.tap = FakeTap(*answers)
    return skills, lambda name, args=None: run(skills.call_tool(name, args or {}, meta(uid, caller=number)))


def test_asking_for_messages_starts_the_check_and_reads_them_after_it(tmp_path, monkeypatch):
    skills, tool = asks(tmp_path, monkeypatch, "31.1", answers=["2468", (b"\1\0" * 800, 0.9)])
    assert tool("read_messages")["speak"].startswith("Please type your PIN")
    words = tool("pin_result")
    assert words["speak"].startswith("Thanks. To check it's you") and "messages" not in words
    assert "From Sam: for Alex." in tool("voice_result")["speak"]
    assert not skills.calls["31.1"].read_after


def test_asking_for_messages_again_mid_check_takes_the_answer(tmp_path, monkeypatch):
    _, tool = asks(tmp_path, monkeypatch, "31.2", answers=["2468", (b"\1\0" * 800, 0.9)])
    tool("read_messages")
    tool("read_messages")  # AVA asks again instead of calling pin_result, then verify_caller for voice_result
    assert "From Sam: for Alex." in tool("verify_caller", {"person": "Alex"})["speak"]


def test_a_failed_check_never_runs_what_was_asked(tmp_path, monkeypatch):
    skills, tool = asks(tmp_path, monkeypatch, "31.3", verdicts=[(False, False)],
                        answers=["2468", (b"\1\0" * 800, 0.9)])
    monkeypatch.setattr(skills.app, "stt", PairStt("golden tractor"))
    tool("read_messages")
    tool("pin_result")
    for name in ("voice_result", "read_messages", "verify_caller"):
        reply = tool(name, {"person": "Alex"})
        assert reply["speak"] == at.NOT_CONFIRMED and "messages" not in reply


def test_a_wrong_pin_gets_a_fixed_sentence(tmp_path, monkeypatch):
    skills, tool = asks(tmp_path, monkeypatch, "31.4", answers=["1357"])
    tool("read_messages")
    wrong = tool("pin_result")
    assert wrong["speak"] == at.WRONG_PIN and not wrong["ok"] and not skills.calls["31.4"].pin_ok


def test_other_numbers_and_several_people_are_still_refused(tmp_path, monkeypatch):
    skills, tool = asks(tmp_path, monkeypatch, "31.5", number="0491570156")
    assert not tool("read_messages")["ok"] and not skills.checks
    skills, tool = asks(tmp_path, monkeypatch, "31.6")
    monkeypatch.setattr(skills.app.voice, "enrolled_people", lambda: ["Alex", "Sam"])
    assert not tool("house_control", {"request": "turn on the lights"})["ok"] and not skills.checks


def test_a_request_does_not_outlive_its_failed_check(tmp_path, monkeypatch):
    skills, tool = asks(tmp_path, monkeypatch, "31.7", answers=["1357", "2468", (b"\1\0" * 800, 0.9)])
    tool("read_messages")
    assert tool("pin_result")["speak"] == at.WRONG_PIN
    assert not skills.calls["31.7"].read_after
    again = tool("verify_caller", {"person": "Alex"})  # a wrong first PIN is final for the call
    assert again["speak"] == at.NOT_CONFIRMED and "messages" not in again and not skills.checks


def test_a_house_request_is_checked_but_never_kept(tmp_path, monkeypatch):
    skills, tool = asks(tmp_path, monkeypatch, "31.8", answers=["2468", (b"\1\0" * 800, 0.9)])
    ran = []

    async def converse(info, request, home=""):
        ran.append(request)
        return {"ok": True}

    monkeypatch.setattr(skills.app, "ha_converse", converse)
    assert tool("house_control", {"request": "turn on the lights"})["speak"].startswith("Please type your PIN")
    tool("pin_result")
    passed = tool("voice_result")
    assert passed["ok"] and "call the tool for what they asked" in passed["status"] and not ran


def slow_judge(skills, monkeypatch, verdict, during):
    async def judge(*args, **kwargs):
        await during()
        return verdict

    monkeypatch.setattr(at, "judge_voice", judge)


def test_nothing_starts_a_second_check_while_an_answer_is_judged(tmp_path, monkeypatch):
    skills, tool = asks(tmp_path, monkeypatch, "31.9", answers=["2468", (b"\1\0" * 800, 0.9), (b"\1\0" * 800, 0.9)])
    monkeypatch.setattr(skills.app, "stt", PairStt("golden tractor"))
    m, late = meta("31.9", caller="0400000000"), []

    async def during():
        for name in ("read_messages", "house_control", "verify_caller", "voice_result"):
            late.append(asyncio.ensure_future(skills.call_tool(name, {"person": "Alex", "request": "lights on"}, m)))
        await asyncio.sleep(0.01)

    slow_judge(skills, monkeypatch, (False, False), during)
    tool("read_messages")
    tool("pin_result")

    async def go():
        return [await skills.call_tool("voice_result", {}, m), *await asyncio.gather(*late)]

    replies = run(go())
    assert len(replies) == 5 and not any(r["ok"] or "messages" in r for r in replies), replies
    assert "31.9" not in skills.checks and len(skills.tap.listened) == 2  # the PIN and one voice check


def test_hanging_up_while_the_answer_is_judged_does_not_reopen_the_call(tmp_path, monkeypatch):
    skills, tool = asks(tmp_path, monkeypatch, "31.10", answers=["2468", (b"\1\0" * 800, 0.9)])

    async def during():
        await skills.call_ended({"call_id": "31.10", "outcome": "caller_hangup"})

    slow_judge(skills, monkeypatch, (True, True), during)
    tool("read_messages")
    tool("pin_result")
    skills.calls["31.10"].voice_person = "Alex"  # as judge_voice's pass would leave it
    assert "messages" not in tool("voice_result") and "31.10" not in skills.calls
