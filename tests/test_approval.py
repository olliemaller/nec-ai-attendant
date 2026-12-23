"""0.12: defences against cloned voices. Phone approval through Home Assistant's mobile app, a start-of-speech
limit and a second challenge round."""
from __future__ import annotations

import asyncio

import numpy as np
from aiohttp import web

import attendant as at
import voiceid as vid
from test_skills import FakeTap, meta, run, skills_for, voice_ready
from test_voice import ME, SOMEONE_ELSE, Script, enrol_alex, make_voice_app, published, session_for, tool

PHONE = {"Alex": "mobile_app_alexs_phone"}


# ---- the Home Assistant side: WebSocket API + the notify service --------------------------------------------
class FakeHA:
    """Home Assistant's WebSocket API and notify service. react(actions) gives the action names "tapped" once the
    notification is sent (actions = [approve, deny] of that notification)."""

    def __init__(self, react, token="tok", subscribe_ok=True):
        self.react, self.token, self.subscribe_ok = react, token, subscribe_ok
        self.sent, self.subscribed, self.ws = [], [], None

    async def websocket(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "auth_required"})
        auth = await ws.receive_json()
        if auth.get("access_token") != self.token:
            await ws.send_json({"type": "auth_invalid"})
            await ws.close()
            return ws
        await ws.send_json({"type": "auth_ok"})
        sub = await ws.receive_json()
        self.subscribed.append(sub)
        await ws.send_json({"id": sub["id"], "type": "result", "success": self.subscribe_ok,
                            "error": None if self.subscribe_ok else {"code": "unauthorized"}})
        self.ws = ws
        async for _ in ws:
            pass
        return ws

    async def notify(self, request):
        body = await request.json()
        self.sent.append((request.match_info["service"], body, request.headers.get("Authorization")))
        for action in self.react([a["action"] for a in body["data"]["actions"]]):
            await self.ws.send_json({"id": 1, "type": "event", "event": {
                "event_type": "mobile_app_notification_action", "data": {"action": action}}})
        return web.json_response([])


async def serve(ha):
    server = web.Application()
    server.router.add_get("/api/websocket", ha.websocket)
    server.router.add_post("/api/services/notify/{service}", ha.notify)
    runner = web.AppRunner(server)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, runner.addresses[0][1]


def verified(**over):
    fields = {"caller": "0400000000", "mode": "outside", "voice_person": "Alex", "pin_ok": True,
              "verified_by": "voice+pin", "call_id": "c1"}
    return at.CallInfo("u1", **{**fields, **over})


def ask(tmp_path, react, *infos, **cfg):
    """Runs App.ask_approval against a fake HA for each info in turn: (outcomes, the fake HA)."""
    app = make_voice_app(tmp_path, approval_notify=PHONE, **cfg)
    ha = FakeHA(react)

    async def go():
        runner, port = await serve(ha)
        app.cfg["ha_url"], app.ha_token = f"http://127.0.0.1:{port}", "tok"
        try:
            return [await app.ask_approval(i, "house", "turn on the lights") for i in infos]
        finally:
            await runner.cleanup()

    return run(go()), ha


def test_approve_on_the_phone(tmp_path):
    # Another notification's buttons and a made-up nonce first: only this request's own action counts.
    outcomes, ha = ask(tmp_path, lambda acts: ["SOMETHING_ELSE", "ATT_APPROVE_" + "0" * 32, acts[0]], verified())
    assert outcomes == ["approved"]
    assert ha.subscribed[0]["type"] == "subscribe_events"
    assert ha.subscribed[0]["event_type"] == "mobile_app_notification_action"
    service, body, auth = ha.sent[0]
    assert service == "mobile_app_alexs_phone" and auth == "Bearer tok"
    approve, deny = body["data"]["actions"]
    assert approve["title"] == "Approve" and deny["title"] == "Deny"
    assert approve["action"].startswith("ATT_APPROVE_") and deny["action"] == "ATT_DENY_" + approve["action"][12:]
    assert len(approve["action"]) == 12 + 32
    assert body["data"]["push"]["interruption-level"] == "time-sensitive"
    # The action, the masked caller and the time; never the whole number.
    assert "***000" in body["message"] and "control the house" in body["message"]
    assert "0400000000" not in str(body)


def test_deny_on_the_phone(tmp_path):
    assert ask(tmp_path, lambda acts: [acts[1]], verified())[0] == ["denied"]


def test_no_answer_times_out(tmp_path):
    assert ask(tmp_path, lambda acts: [], verified(), approval_timeout=0.3)[0] == ["timeout"]


def test_a_wrong_nonce_is_ignored(tmp_path):
    wrong = lambda acts: [acts[0][:-1] + "x", acts[0] + "0", acts[0].lower()]  # noqa: E731
    assert ask(tmp_path, wrong, verified(), approval_timeout=0.3)[0] == ["timeout"]


def test_a_replayed_approval_doesnt_count_for_a_new_request(tmp_path):
    first = []

    def react(acts):
        if not first:
            first.append(acts[0])
            return [acts[0]]
        return [first[0]]  # the first request's Approve, sent again during the second

    outcomes, ha = ask(tmp_path, react, verified(), verified(call_id="c2"), approval_timeout=0.3)
    assert outcomes == ["approved", "timeout"]
    assert ha.sent[0][1]["data"]["actions"] != ha.sent[1][1]["data"]["actions"]  # a fresh nonce each time


def test_home_assistant_down_fails_closed(tmp_path):
    app = make_voice_app(tmp_path, approval_notify=PHONE, ha_url="http://127.0.0.1:9", ha_timeout=1)
    app.ha_token = "tok"
    assert run(app.ask_approval(verified(), "house")) == "error"
    app.ha_token = ""
    assert run(app.ask_approval(verified(), "house")) == "error"


def test_a_refused_token_or_subscription_fails_closed(tmp_path):
    app = make_voice_app(tmp_path, approval_notify=PHONE)

    async def go(ha):
        runner, port = await serve(ha)
        app.cfg["ha_url"], app.ha_token = f"http://127.0.0.1:{port}", "tok"
        try:
            return await app.ask_approval(verified(), "house")
        finally:
            await runner.cleanup()

    assert run(go(FakeHA(lambda acts: [acts[0]], token="other"))) == "error"
    ha = FakeHA(lambda acts: [acts[0]], subscribe_ok=False)  # e.g. a non-admin HA user
    assert run(go(ha)) == "error" and not ha.sent  # nothing is sent that couldn't be heard back


# ---- when approval is asked for ------------------------------------------------------------------------------
def test_who_needs_approval(tmp_path):
    cfg = make_voice_app(tmp_path, approval_notify=PHONE).cfg
    assert at.approval_step(cfg, verified(), "house") == "ask"
    assert at.approval_step(cfg, verified(), "messages") == "ask"
    assert at.approval_step(cfg, verified(), "announce") == ""  # not in voice_two_factor
    assert at.approval_step(cfg, verified(mode="internal"), "house") == ""  # house phones are exempt
    assert at.approval_step(cfg, verified(test=True), "house") == ""  # dashboard test calls notify nobody
    assert at.approval_step(cfg, verified(voice_person="Sam"), "house") == ""  # no phone: as before 0.12
    assert "no phone set up" in at.approval_step({**cfg, "approval_required": True}, verified(voice_person="Sam"),
                                                 "house")
    once = verified(approvals={"house": "approved"})
    assert at.approval_step(cfg, once, "house") == "" and at.approval_step(cfg, once, "messages") == "ask"
    assert "already refused" in at.approval_step(cfg, verified(approvals={"messages": "denied"}), "house")
    assert at.approval_step(cfg, verified(approvals={"house": "timeout"}), "house") == "ask"
    assert at.approval_target({"approval_notify": {"alex": "notify.mobile_app_x"}}, "Alex") == "mobile_app_x"


def test_config_checks_the_notify_services(tmp_path):
    cfg = make_voice_app(tmp_path).cfg
    assert not at.config_problems(cfg)
    for bad in ({"Alex": "../api/states"}, {"Alex": 3}, ["mobile_app_x"]):
        assert any("approval_notify" in p for p in at.config_problems(at.Config({**cfg, "approval_notify": bad})))


# ---- a call answered here ------------------------------------------------------------------------------------
def approving(app, *outcomes):
    """ask_approval gives these outcomes in turn; returns the (action, request) asked about."""
    asked, left = [], list(outcomes)

    async def ask_approval(info, action, request=""):
        asked.append((action, request))
        return left.pop(0)

    app.ask_approval = ask_approval
    return asked


def house_app(tmp_path, **cfg):
    app = make_voice_app(tmp_path, approval_notify=PHONE, **cfg)
    enrol_alex(app, pin="4729")
    sent = []

    async def converse(info, request, home=""):
        sent.append(request)
        return {"ok": True, "result": "Done."}

    app.ha_converse = converse
    return app, sent


def test_house_control_waits_for_approval(tmp_path):
    app, sent = house_app(tmp_path)
    asked = approving(app, "approved")
    info = verified()
    res, _ = tool(app, info, "house_control", {"request": "turn on the lights"})
    assert res["ok"] and info.pending == "approve" and not sent
    assert info.pending_args == {"then": "house", "request": "turn on the lights", "home": ""}
    s = session_for(app, info)
    sc = Script(s, [])
    note = run(s.approve(info, info.pending_args))
    assert sc.said == [at.APPROVAL_PROMPT] and asked == [("house", "turn on the lights")]
    assert note.startswith("Approved on their phone") and sent == ["turn on the lights"]
    assert info.verified_by == "voice+pin+app"
    info.pending = ""
    res, _ = tool(app, info, "house_control", {"request": "turn off the lights"})  # once per call
    assert res["ok"] and not info.pending and sent[-1] == "turn off the lights" and len(asked) == 1


def test_a_deny_refuses_alerts_and_counts_towards_the_lockout(tmp_path):
    app, sent = house_app(tmp_path, voice_max_fails=1)
    seen = published(app)
    approving(app, "denied")
    info = verified()
    tool(app, info, "house_control", {"request": "turn on the lights"})
    note = run(session_for(app, info).approve(info, info.pending_args))
    assert "denied" in note and not sent and info.verified_by == "voice+pin"
    alerts = [d for k, d in seen if k == "security"]
    assert [a["kind"] for a in alerts] == ["approval_denied", "lockout"]
    assert alerts[0]["action"] == "house" and alerts[0]["caller"] == "***000"
    assert app.voice.locked("Alex", "voice")
    info.pending = ""
    res, _ = tool(app, info, "read_messages", {})  # nothing else on this call
    assert res["ok"] is False and "already refused" in res["error"] and not info.pending


def test_a_timeout_refuses_and_alerts(tmp_path):
    app, sent = house_app(tmp_path)
    seen = published(app)
    approving(app, "timeout", "approved")
    info = verified()
    tool(app, info, "house_control", {"request": "turn on the lights"})
    note = run(session_for(app, info).approve(info, info.pending_args))
    assert "in time" in note and not sent
    assert [d["kind"] for k, d in seen if k == "security"] == ["approval_timeout"]
    assert not app.voice.locked("Alex", "voice") and not app.store.voice_checks()  # not a failed check
    tool(app, info, "house_control", {"request": "turn on the lights"})  # they can ask again
    assert info.pending == "approve"


def test_home_assistant_down_refuses_on_a_call(tmp_path):
    app, sent = house_app(tmp_path, ha_url="http://127.0.0.1:9", ha_timeout=1)
    app.ha_token = "tok"
    info = verified()
    tool(app, info, "house_control", {"request": "turn on the lights"})
    note = run(session_for(app, info).approve(info, info.pending_args))
    assert "isn't working" in note and not sent and info.approvals == {"house": "error"}


def test_the_pin_then_approval_then_the_messages(tmp_path):
    app, _ = house_app(tmp_path)
    approving(app, "approved")
    app.store.message(None, {"for_person": "Alex", "caller_name": "Sam", "message": "Call the plumber"})
    info = verified(pin_ok=False, verified_by="voice")
    res, _ = tool(app, info, "read_messages", {})
    assert info.pending == "pin"  # the PIN first, so a PIN guesser can't make the phone buzz
    s = session_for(app, info)
    script = Script(s, [])

    async def typed(timeout):
        s.digits.extend(list("4729#"))
        return None

    s.listen = typed
    note = run(s.pin_check(info, "", "", "messages"))
    assert note.startswith("PIN correct. Approved on their phone") and "Call the plumber" not in note
    assert "Call the plumber" in script.said[-1]  # said to the caller, not given to the model
    assert info.verified_by == "voice+pin+app"


def test_who_is_home_can_need_approval(tmp_path):
    app, _ = house_app(tmp_path, voice_two_factor=["house", "messages", "who_is_home"])
    approving(app, "approved")

    async def look_up(info, topic, day=""):
        return {"ok": True, "result": "Sam is home."}

    app.look_up = look_up
    info = verified()
    res, _ = tool(app, info, "look_up", {"topic": "who_is_home"})
    assert info.pending == "approve" and info.pending_args == {"then": "who_is_home"}
    assert "Sam is home" in run(session_for(app, info).approve(info, info.pending_args))
    weather = verified()
    tool(app, weather, "look_up", {"topic": "weather"})
    assert not weather.pending


def test_house_phones_and_people_without_a_phone(tmp_path):
    app, sent = house_app(tmp_path)
    approving(app)  # any ask would fail the test
    res, _ = tool(app, at.CallInfo("u2", caller="103", mode="internal"), "house_control", {"request": "lights on"})
    assert res["ok"] and sent == ["lights on"]
    app.store.save_voiceprint("Sam", SOMEONE_ELSE.tolist(), "test.onnx", 6, 0.9)
    sam = verified(voice_person="Sam")
    assert tool(app, sam, "house_control", {"request": "lights off"})[0]["ok"] and sent[-1] == "lights off"
    app.cfg["approval_required"] = True
    res, _ = tool(app, verified(voice_person="Sam"), "house_control", {"request": "lights off"})
    assert res["ok"] is False and "no phone set up" in res["error"] and len(sent) == 2


def test_hanging_up_while_waiting_stops_the_wait(tmp_path):
    app, sent = house_app(tmp_path)
    cancelled = []

    async def ask_approval(info, action, request=""):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    app.ask_approval = ask_approval
    info = verified()
    s = session_for(app, info)
    Script(s, [])

    async def go():
        task = asyncio.create_task(s.approve(info, {"then": "house", "request": "lights on"}))
        await asyncio.sleep(0.1)
        s.closed = True
        try:
            await task
        except at.Hangup:
            return "hung up"

    assert run(go()) == "hung up" and cancelled and not sent


# ---- AVA calls (Skills) --------------------------------------------------------------------------------------
def ava(tmp_path, monkeypatch, *outcomes, **over):
    skills, events = skills_for(tmp_path, monkeypatch, approval_notify=PHONE, **over)
    sent = []

    async def ha_converse(info, request, home=""):
        sent.append(request)
        return {"ok": True, "result": "Done."}

    monkeypatch.setattr(skills.app, "ha_converse", ha_converse)
    skills.asked = approving(skills.app, *outcomes)
    skills.route("0400000000", "40.1")
    info = skills.calls["40.1"]
    info.voice_person, info.pin_ok, info.verified_by = "Alex", True, "voice+pin"
    return skills, events, sent, meta("40.1", "Turn on the lights", caller="0400000000")


def test_ava_house_control_waits_for_approval(tmp_path, monkeypatch):
    skills, _, sent, m = ava(tmp_path, monkeypatch, "approved")
    assert "approval_result" in [t["name"] for t in skills.tools()]

    async def go():  # one event loop: the approval runs as a task between the two tool calls
        asked = await skills.call_tool("house_control", {"request": "turn on the lights"}, m)
        assert asked["ok"] and asked["speak"] == asked["say"] == at.APPROVAL_PROMPT and not sent
        # AVA keeps no tool history: asking for the house again gives the approval's result.
        return await skills.call_tool("house_control", {"request": "turn on the lights"}, m)

    done = run(go())
    assert done["ok"] and done["house_control"]["result"] == "Done." and sent == ["turn on the lights"]
    assert skills.calls["40.1"].verified_by == "voice+pin+app" and "40.1" not in skills.checks
    assert run(skills.call_tool("house_control", {"request": "turn off the lights"}, m))["ok"]
    assert sent[-1] == "turn off the lights" and len(skills.asked) == 1


def test_ava_deny_and_timeout(tmp_path, monkeypatch):
    skills, events, sent, m = ava(tmp_path, monkeypatch, "timeout", "denied")

    async def ask(name, args):
        await skills.call_tool(name, args, m)
        return await skills.call_tool("approval_result", {}, m)

    late = run(ask("read_messages", {}))
    assert late["ok"] is False and "in time" in late["error"]
    denied = run(ask("house_control", {"request": "turn on the lights"}))
    assert denied["ok"] is False and "denied" in denied["error"] and not sent
    kinds = [extra["kind"] for stage, extra in events if stage == "security"]
    assert kinds == ["approval_timeout", "approval_denied"]
    late_ask = run(skills.call_tool("approval_result", {}, m))  # a late ask after both ended: what happened
    assert late_ask["ok"] and late_ask["status"].startswith("already done:") and "denied" in late_ask["status"]


def test_ava_keeps_polling_a_slow_phone(tmp_path, monkeypatch):
    skills, _, sent, m = ava(tmp_path, monkeypatch)
    monkeypatch.setattr(at, "APPROVAL_POLL_S", 0.05)

    async def slow(info, action, request=""):
        await asyncio.sleep(0.2)
        return "approved"

    skills.app.ask_approval = slow

    async def go():
        await skills.call_tool("house_control", {"request": "turn on the lights"}, m)
        first = await skills.call_tool("approval_result", {}, m)
        await asyncio.sleep(0.2)
        return first, await skills.call_tool("approval_result", {}, m)

    first, second = run(go())
    assert first["status"] == "still waiting for their phone" and second["ok"] and sent


def test_ava_pin_then_approval(tmp_path, monkeypatch):
    skills, _, sent, m = ava(tmp_path, monkeypatch, "approved")
    voice_ready(skills, monkeypatch, [])
    import voiceid
    monkeypatch.setattr(voiceid, "check_pin", lambda pin, stored: pin == "2468")
    skills.tap = FakeTap("2468")
    skills.calls["40.1"].pin_ok, skills.calls["40.1"].verified_by = False, "voice"

    async def go():
        asked = await skills.call_tool("house_control", {"request": "turn on the lights"}, m)
        assert "PIN" in asked["speak"]
        pin = await skills.call_tool("pin_result", {}, m)
        return pin, await skills.call_tool("house_control", {"request": "turn on the lights"}, m)

    pin, done = run(go())
    assert pin["ok"] and pin["status"] == "PIN correct" and pin["speak"] == at.APPROVAL_PROMPT and not sent[:-1]
    assert done["ok"] and sent == ["turn on the lights"]


def test_ava_hang_up_cancels_the_wait(tmp_path, monkeypatch):
    skills, _, _, m = ava(tmp_path, monkeypatch)

    async def forever(info, action, request=""):
        await asyncio.sleep(30)

    skills.app.ask_approval = forever

    async def go():
        await skills.call_tool("house_control", {"request": "turn on the lights"}, m)
        task = skills.checks["40.1"]["task"]
        await skills.call_ended({"call_id": "40.1:3f2c"})
        await asyncio.sleep(0)
        return task.cancelled()

    assert run(go()) and "40.1" not in skills.checks


def test_ava_handover_keeps_the_approval(tmp_path, monkeypatch):
    skills, _, sent, _ = ava(tmp_path, monkeypatch)
    skills.calls["40.1"].approvals["house"] = "approved"
    skills.route("0400000000", "40.2", "house_control", "40.1")
    m2 = meta("40.2", "Turn on the lights", caller="0400000000")
    assert run(skills.call_tool("house_control", {"request": "turn on the lights"}, m2))["ok"] and sent


# ---- liveness: start-of-speech limit and two rounds ---------------------------------------------------------
def test_answer_late():
    cfg = {"voice_answer_within": 3.5, "voice_answer_start_within": 2.0}
    assert not at.answer_late(cfg, 1.4) and at.answer_late(cfg, 2.1)
    assert not at.answer_late({**cfg, "voice_answer_start_within": 0}, 3.0)  # 0 = only the old limit
    assert at.answer_late({**cfg, "voice_answer_start_within": 0}, 3.6)
    assert at.DEFAULTS["voice_challenge_rounds"] == 2 and at.DEFAULTS["voice_answer_start_within"] == 2.0


def rounds_check(tmp_path, monkeypatch, embeddings, answers, late=0.0, **cfg):
    app = make_voice_app(tmp_path, voice_challenge_rounds=2, **cfg)
    enrol_alex(app)
    phrases = iter(["purple wombat seven four", "golden tractor one nine", "pink koala eight two"])
    monkeypatch.setattr(vid, "challenge_phrase", lambda rng=None: next(phrases))
    embs = list(embeddings)

    async def embed(pcm):
        return embs.pop(0)

    app.voice.embed = embed
    info = at.CallInfo("u1", caller="0400000000", mode="outside", call_id="c1")
    s = session_for(app, info)
    sc = Script(s, answers)
    if late:
        inner = s._answer

        async def slow(timeout):
            await asyncio.sleep(late)
            return await inner(timeout)

        s._answer = slow
    return app, info, sc, run(s.voice_check(info, "Alex"))


def test_two_rounds_with_fresh_words(tmp_path, monkeypatch):
    app, info, sc, note = rounds_check(tmp_path, monkeypatch, [ME, ME], ["purple wombat 7 4", "golden tractor 1 9"])
    assert "passed" in note and info.voice_person == "Alex"
    # each round: the lead at normal speed, then the words slowly, two at a time with an answer after each
    assert sc.said[0].startswith("To check it's you") and sc.said[1:3] == ["purple wombat.", "seven four."]
    assert sc.said[3].startswith("Thanks. And now these words") and sc.said[4:] == ["golden tractor.", "one nine."]
    assert [c["passed"] for c in app.store.voice_checks()] == [True, True]


def test_the_second_round_must_pass_too(tmp_path, monkeypatch):
    # The voice must pass in each round on its own (the minimum counts): one good round doesn't carry a bad one.
    app, info, sc, note = rounds_check(tmp_path, monkeypatch, [ME, SOMEONE_ELSE],
                                       ["purple wombat 7 4", "golden tractor 1 9"])
    assert "failed" in note and info.voice_person == "" and len(sc.said) == 6
    _, info, _, note = rounds_check(tmp_path / "b", monkeypatch, [ME, ME, ME],
                                    ["purple wombat 7 4", "orange kangaroo", "pink koala 8 2"])
    assert "passed" in note  # misheard words get the one retry, in either round
    _, info, sc, note = rounds_check(tmp_path / "c", monkeypatch, [ME, ME, ME],
                                     ["purple wombat 7 4", "orange kangaroo", "orange kangaroo"])
    assert "failed" in note and len(sc.said) == 9


def test_a_slow_start_fails_the_start_limit(tmp_path, monkeypatch):
    # The fake answer is 2 s long and comes back 2.5 s after the prompt (plus the echo tail): it started ~0.85 s
    # after the prompt ended. Over a 0.5 s start limit, inside the old 3.5 s one.
    app, info, _, note = rounds_check(tmp_path, monkeypatch, [ME], ["purple wombat 7 4"], late=2.5,
                                      voice_answer_start_within=0.5)
    assert "failed" in note and app.store.voice_checks()[0]["detail"].startswith("answered after")


def test_ava_two_rounds(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch, voice_challenge_rounds=2)
    seen = voice_ready(skills, monkeypatch, [(True, True), (True, True)])
    skills.tap = FakeTap((b"\0\0" * 800, 0.9), (b"\0\0" * 800, 0.8))
    skills.route("0400000000", "41.1")
    m = meta("41.1", "It's Alex.", caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    one = run(skills.call_tool("voice_result", {}, m))
    assert one["ok"] and one["say"].startswith("Thanks. And now these words") and one["status"].endswith("one more")
    assert skills.calls["41.1"].voice_person == ""
    two = run(skills.call_tool("verify_caller", {"person": "Alex"}, m))  # AVA asks again: round two's result
    assert two["ok"] and "the caller is Alex" in two["status"] and len(seen) == 2


def test_ava_second_round_failing(tmp_path, monkeypatch):
    skills, events = skills_for(tmp_path, monkeypatch, voice_challenge_rounds=2)
    voice_ready(skills, monkeypatch, [(True, True), (False, True)], pin=False)
    skills.tap = FakeTap((b"\0\0" * 800, 0.9), (b"\0\0" * 800, 0.8))
    skills.route("0400000000", "42.1")
    m = meta("42.1", "It's Alex.", caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    run(skills.call_tool("voice_result", {}, m))
    failed = run(skills.call_tool("voice_result", {}, m))
    assert failed["ok"] is False and "failed" in failed["status"] and skills.calls["42.1"].voice_person == ""


def test_ava_a_late_answer_gets_no_pin_fallback(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    seen = voice_ready(skills, monkeypatch, [(False, True)])  # right words, a PIN is set
    skills.tap = FakeTap((b"\0\0" * 800, 2.6))  # but they only started 2.6 s after the prompt
    skills.route("0400000000", "43.1")
    m = meta("43.1", "It's Alex.", caller="0400000000")
    run(skills.call_tool("verify_caller", {"person": "Alex"}, m))
    res = run(skills.call_tool("voice_result", {}, m))
    assert seen[0][2] is True and res["ok"] is False and "failed" in res["status"] and "43.1" not in skills.checks


def test_listening_ignores_the_echo_tail():
    async def go():
        lst = at.Listening("1.4", 500)
        lst.echo_s = 0.35
        loud = np.full(160, 4000, np.int16)
        t0 = at.time.monotonic() - 10
        lst.heard += [(t0 + i * 0.02, loud) for i in range(50)]  # the prompt, a second long
        lst.caller += [(t0 + 1.0 + i * 0.02, loud) for i in range(5)]  # its echo on the caller's side
        lst.caller += [(t0 + 1.9 + i * 0.02, loud) for i in range(40)]  # the caller, 0.9 s after the prompt
        return await asyncio.wait_for(lst.answer(t0, 3.5), 1.0)

    pcm, started = run(go())
    assert 0.85 < started < 0.95
