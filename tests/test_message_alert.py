"""Phone alerts for messages: who gets them, what they show, urgent ones, and the "Block number" button."""
from __future__ import annotations

import asyncio
import json
import logging

import pytest
from aiohttp import web

import attendant as at
from test_approval import serve
from test_skills import meta, run, skills_for
from test_voice import make_voice_app

PHONES = {"Alex": "mobile_app_alexs_phone", "Sam": "notify.mobile_app_sams_phone"}
CALLER = "0400000000"
WORDS = "please tell Alex the footy training moved to six"


class FakeHA:
    """Home Assistant's WebSocket API and notify service, as test_approval's, but it can drop its connections."""

    def __init__(self, admin=True):
        self.admin, self.sent, self.open, self.connects = admin, [], [], 0

    async def websocket(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.connects += 1
        await ws.send_json({"type": "auth_required"})
        await ws.receive_json()
        await ws.send_json({"type": "auth_ok"})
        sub = await ws.receive_json()
        await ws.send_json({"id": sub["id"], "type": "result", "success": self.admin})
        self.open.append(ws)
        async for _ in ws:
            pass
        self.open.remove(ws)
        return ws

    async def notify(self, request):
        self.sent.append((request.match_info["service"], await request.json()))
        return web.json_response([])

    async def tap(self, action):
        for ws in self.open:
            await ws.send_json({"id": 1, "type": "event", "event": {
                "event_type": "mobile_app_notification_action", "data": {"action": action}}})


async def until(check):
    for _ in range(500):
        if check():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("it never happened")


async def no_button(*_):
    """For tests without a fake Home Assistant: nothing may listen for taps at the default ha_url."""
    return ""


def alert_app(tmp_path, **cfg):
    app = make_voice_app(tmp_path, **{"approval_notify": PHONES, "message_alerts": "Sam", "ha_timeout": 1, **cfg})
    app.ha_token = "tok"

    async def ha_event(info, stage, **extra):
        pass

    app.ha_event = ha_event
    return app


def with_ha(app, scenario, ha=None):
    """Runs scenario(ha) with the app pointed at a fake Home Assistant, then stops what is still running."""
    ha = ha or FakeHA()

    async def go():
        runner, port = await serve(ha)
        app.cfg["ha_url"] = f"http://127.0.0.1:{port}"
        try:
            await scenario(ha)
        finally:
            for task in list(app.bg):
                task.cancel()
            await asyncio.gather(*app.bg, return_exceptions=True)
            await runner.cleanup()

    run(go())
    return ha


def caller(*heard, **over):
    return at.CallInfo("u1", **{"caller": CALLER, "call_id": "c1", "heard": ["it's Jordan", *(heard or [WORDS])], **over})


async def leave(app, info, message="the footy training moved to six", for_person="Alex", **args):
    result, _ = await app.brain.tool(info, "take_message", {
        "for_person": for_person, "caller_name": "Jordan", "message": message, **args})
    assert result["ok"], result


def one_alert(app, info, **args):
    """The (phones, payload) of the alert for one message left on this call."""
    async def scenario(ha):
        await leave(app, info, **args)
        await until(lambda: ha.sent)
        await asyncio.sleep(0.05)

    sent = with_ha(app, scenario).sent
    assert all(body == sent[0][1] for _, body in sent)
    return [service for service, _ in sent], sent[0][1]


# ---- who gets it, and what it shows --------------------------------------------------------------------------
def test_the_alert_goes_to_the_person_it_is_for(tmp_path):
    phones, body = one_alert(alert_app(tmp_path), caller())
    assert phones == ["mobile_app_alexs_phone"]
    assert body["title"] == "Phone message for Alex"
    assert body["message"] == ("Jordan (***000): the footy training moved to six\n"
                               "Press and hold to block the number.")
    (button,) = body["data"]["actions"]
    assert button["title"] == "Block number" and len(button["action"]) == len("ATT_BLOCK_") + 32
    assert "push" not in body["data"] and CALLER not in str(body)


@pytest.mark.parametrize("for_person, title", [("anyone", "Phone message"), ("the study", "Phone message for the study")])
def test_a_message_for_nobody_with_a_phone_goes_to_the_chosen_person(tmp_path, for_person, title):
    phones, body = one_alert(alert_app(tmp_path), caller(), for_person=for_person)
    assert phones == ["mobile_app_sams_phone"] and body["title"] == title


@pytest.mark.parametrize("over, info", [({"message_alerts": ""}, {}), ({"approval_notify": {}}, {}),
                                        ({}, {"test": True})])
def test_off_without_phones_or_on_a_test_call_nothing_is_sent(tmp_path, over, info):
    assert at.DEFAULTS["message_alerts"] == ""
    app = alert_app(tmp_path, **over)

    async def scenario(ha):
        call = caller("it's urgent", WORDS, **info)
        await leave(app, call)
        await app.call_ended(call, hung_up=True)
        await asyncio.sleep(0.1)

    ha = with_ha(app, scenario)
    assert not ha.sent and not ha.connects


def test_a_saved_name_is_shown_beside_the_name_they_gave(tmp_path):
    app = alert_app(tmp_path)
    app.store.set_contacts([{"number": "+61 400 000 000", "name": "Nan"}])
    _, body = one_alert(app, caller())
    assert body["message"].startswith("Jordan (saved as Nan, ***000): the footy training")
    # A call with a voice check quotes nothing they said, but the saved name is the household's own.
    app = alert_app(tmp_path / "b")
    app.store.set_contacts([{"number": CALLER, "name": "Nan"}])
    _, body = one_alert(app, caller(checked=True))
    assert body["message"].startswith("Someone (saved as Nan, ***000) left a message.")


def test_a_saved_name_never_reaches_the_ai_and_house_phones_have_none(tmp_path):
    app = alert_app(tmp_path)
    app.store.set_contacts([{"number": CALLER, "name": "Nan"}, {"number": "101", "name": "Nan"}])
    assert "Nan" not in " ".join(app.brain._call_details(caller()))
    assert app.contact(caller()) == "Nan"
    assert app.contact(caller(caller="101", mode="internal")) == app.contact(caller(caller="")) == ""


def test_a_strangers_words_are_kept_short_and_plain(tmp_path):
    assert at.alert_words("hi\x1b[2J\u202e{{ states('x') }}\nthere") == "hi [2J states('x') there"
    assert at.alert_words("my pin is 4 7, 2 9 thanks") == "my pin is [number] thanks"
    assert at.alert_words("it's four seven two nine") == "it's [number]"
    assert at.alert_words("a <b>bold</b> one") == "a b bold /b one"
    for code in ("fourteen ninety two", "twenty twenty", "four hundred seventy two", "four hundred and seventy two",
                 "4/7/2/9", "4 and 7 and 2 and 9", "ten thirty", "two thousand and six", "double four nine one",
                 "one thousand", "four seven um two nine", "4 then 7 then 2 then 9", "4:7:2:9", "4\u20117\u20112\u20119",
                 "4\u00b77\u00b72\u00b79", "4_7_2_9"):
        assert at.alert_words(f"my code is {code} thanks") == "my code is [number] thanks", code
    for time_said in ("at ten thirty", "before twelve forty five", "at 10.30", "10:30", "at six", "for twenty minutes"):
        assert at.alert_words(f"call me {time_said} please") == f"call me {time_said} please"
    assert at.alert_words("the code's from twelve thirty four") == "the code's from [number]"
    assert at.alert_words("at ten thirty two nine") == "at [number]"
    assert at.alert_words("call 0400 000 000 before 6:30") == "call [number] before 6:30"
    assert len(at.alert_words("word " * 100)) <= at.ALERT_CHARS


@pytest.mark.parametrize("over", [{"checked": True}, {"voice_person": "Alex"}])
def test_a_call_with_a_voice_check_is_never_quoted(tmp_path, over):
    _, body = one_alert(alert_app(tmp_path), caller(**over))
    assert body["message"].startswith("Someone (***000) left a message. Read it on the dashboard.")
    assert "footy" not in str(body) and "Jordan" not in str(body)


def test_a_started_voice_check_is_remembered(tmp_path):
    app = alert_app(tmp_path)
    app.voice.enrolled_people = lambda: ["Alex"]
    info = caller()
    run(app.brain.tool(info, "verify_caller", {"person": "Alex"}))
    assert info.checked


# ---- one alert per message, and urgent ones ------------------------------------------------------------------
@pytest.mark.parametrize("said, urgent", [
    (["It\u2019s urgent."], True), (["can he call me urgently"], True), (["this is an emergency"], True),
    (["It's not a sales call, it's urgent"], True), (["no it's urgent"], True),
    (["it's not urgent"], False), (["it isn't really urgent"], False), (["nothing urgent"], False),
    (["it's not an emergency"], False), (["I don't think it's urgent"], False), (["non-urgent"], False),
    (["if it's urgent he can text me"], False), (["I work at urgent care"], False), (["soon please"], False),
    (["it's urgent", "actually, it's not that urgent"], False), (["it's not an emergency but it is urgent"], True),
    (["not that it's urgent"], False), (["it's not like it's urgent"], False), (["I wouldn't say it's urgent"], False),
    (["I don't think that it's urgent"], False), (["it isn't anything urgent"], False),
    (["it doesn't need to be urgent"], False), (["it's no longer urgent"], False), (["less urgent now"], False),
    (["is it urgent? no"], False), (["he told me it was urgent last week"], False),
    (["this is an emergency services levy survey"], False), (["I'm not sure if it's urgent"], False),
    (["if there's an emergency call me"], False), (["it's not so urgent"], False),
    (["see if he can call me urgently"], True), (["can you check if Sam is there it's urgent"], True),
    (["we've had an emergency"], True), (["there's been an emergency"], True),
    (["it's not a sales call it's urgent"], True), (["I was wondering if he could call me urgently"], True),
    (["I can't wait because it's urgent"], True), (["I can't reach him and I need him urgently"], True),
    (["he reckons it's urgent but it isn't"], False), (["urgent? nah"], False), (["it used to be urgent"], False),
    (["he hasn't rung me back I need to speak to him urgently"], True), (["I don't think I need him urgently"], False)])
def test_urgent_is_what_the_caller_said(said, urgent):
    assert at.says_urgent(said) is urgent


def test_an_urgent_alert_is_time_sensitive(tmp_path):
    _, body = one_alert(alert_app(tmp_path), caller(WORDS, "it's urgent"))
    assert body["title"] == "Urgent phone message for Alex"
    assert body["data"]["push"] == {"interruption-level": "time-sensitive"}


def test_an_update_alerts_again_only_when_it_becomes_urgent(tmp_path):
    app, info = alert_app(tmp_path), caller(WORDS, "and bring the green jumper")
    app.call_started(info)

    async def scenario(ha):
        await leave(app, info)
        await until(lambda: len(ha.sent) == 1)
        await leave(app, info, "bring the green jumper")
        await app.call_ended(info, hung_up=False)
        await asyncio.sleep(0.1)
        assert len(ha.sent) == 1
        info.heard.append("oh and it's urgent")  # after the message was saved: the model needn't notice
        await app.call_ended(info, hung_up=True)
        await app.call_ended(info, hung_up=True)
        await until(lambda: len(ha.sent) == 2)
        await asyncio.sleep(0.1)

    ha = with_ha(app, scenario)
    assert [b["title"] for _, b in ha.sent] == ["Phone message for Alex", "Urgent phone message for Alex"]
    assert "green jumper" in ha.sent[1][1]["message"]
    assert len(app.store.list_messages()) == 1


def test_one_number_can_only_cause_so_many_urgent_alerts(tmp_path):
    guard = alert_app(tmp_path).guard
    assert [guard.admit_urgent(caller()) for _ in range(5)] == [True] * at.URGENT_PER_DAY + [False] * 2
    assert guard.admit_urgent(caller(caller="0400000001"))
    guard.urgent = {k: [t - 86401 for t in times] for k, times in guard.urgent.items()}
    assert guard.admit_urgent(caller())


def test_past_the_limit_the_alert_is_an_ordinary_one(tmp_path):
    app = alert_app(tmp_path)
    app.guard.admit_urgent = lambda info: False
    _, body = one_alert(app, caller(WORDS, "it's urgent"))
    assert body["title"] == "Phone message for Alex" and "push" not in body["data"]


def test_faked_numbers_share_a_daily_total_of_urgent_alerts(tmp_path):
    guard = alert_app(tmp_path).guard
    admitted = [guard.admit_urgent(caller(caller=f"04000001{n:02}")) for n in range(at.URGENT_PER_DAY_ALL + 5)]
    assert admitted == [True] * at.URGENT_PER_DAY_ALL + [False] * 5


@pytest.mark.parametrize("known", [{"allowlisted": True}, {"caller": "103", "mode": "internal"}])
def test_known_callers_dont_use_up_the_totals_and_arent_stopped_by_them(tmp_path, monkeypatch, known):
    monkeypatch.setattr(at, "URGENT_PER_DAY_ALL", 1)
    monkeypatch.setattr(at, "ALERTS_PER_DAY", 1)
    guard = alert_app(tmp_path).guard
    assert [guard.admit_urgent(caller(**known)) for _ in range(4)] == [True] * 3 + [False]  # still 3 per number
    assert [guard.admit_alert(caller(**known)) for _ in range(3)] == ["send"] * 3
    stranger = caller(caller="0400000001")
    assert guard.admit_urgent(stranger) and not guard.admit_urgent(stranger)
    assert [guard.admit_alert(stranger) for _ in range(3)] == ["send", "last", ""]
    assert guard.admit_alert(caller(**known)) == "send"
    guard.urgent = {k: v for k, v in guard.urgent.items() if k[0] == "0400000001"}  # the total is still used up
    assert guard.admit_urgent(caller(**known))


def test_a_flood_of_messages_ends_in_one_last_alert(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "ALERTS_PER_DAY", 2)
    app = alert_app(tmp_path)

    async def scenario(ha):
        for n in range(5):
            info = caller(caller=f"040000010{n}", call_id=f"f{n}")
            app.call_started(info)
            await leave(app, info)
            await asyncio.sleep(0.05)
        await until(lambda: len(ha.sent) == 3)  # two alerts, then the last one
        info.heard.append("it's urgent")  # an urgent one still gets through
        await app.call_ended(info, hung_up=True)
        await until(lambda: len(ha.sent) == 4)
        await asyncio.sleep(0.1)
        app.guard.alerts = (app.guard.alerts[0] - 86401, app.guard.alerts[1])  # a day later
        await leave(app, caller(caller="0400000200"))
        await until(lambda: len(ha.sent) == 5)

    sent = with_ha(app, scenario).sent
    assert [b["title"] for _, b in sent] == ["Phone message for Alex"] * 2 + [
        "More phone messages", "Urgent phone message for Alex", "Phone message for Alex"]
    assert sent[2][1]["message"] == (
        "There have been 2 message alerts in a day, so new messages are only on the dashboard for now. House phones and "
        "allowlisted numbers still come through, and urgent ones up to 10 a day.")
    assert sent[2][0] == "mobile_app_sams_phone"  # the chosen person's, not Alex's
    assert len(app.store.list_messages()) == 5  # all saved (the sixth had no call on record)


# ---- AVA calls -----------------------------------------------------------------------------------------------
def ava(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch, approval_notify=PHONES, message_alerts="Sam", ha_timeout=1)
    skills.app.ha_token = "tok"
    return skills


def test_ava_calls_alert_and_urgent_said_at_the_end_counts(tmp_path, monkeypatch):
    skills = ava(tmp_path, monkeypatch)

    async def scenario(ha):
        skills.route(CALLER, "7.1")
        result = await skills.call_tool("take_message", {
            "for_person": "Alex", "caller_name": "Jordan", "message": "the footy training moved to six"},
            meta("7.1", "it's Jordan", WORDS, caller=CALLER))
        assert result["ok"]
        await until(lambda: len(ha.sent) == 1)
        await skills.call_ended({"call_id": "7.1", "outcome": "caller_hangup", "transcript": [
            {"role": "user", "content": f"it's Jordan, {WORDS}"}, {"role": "user", "content": "it's urgent"}]})
        await until(lambda: len(ha.sent) == 2)

    ha = with_ha(skills.app, scenario)
    assert [b["title"] for _, b in ha.sent] == ["Phone message for Alex", "Urgent phone message for Alex"]


def test_the_after_call_fallback_alerts_without_the_words(tmp_path, monkeypatch):
    skills = ava(tmp_path, monkeypatch)

    async def no_model(*args, **kw):
        raise RuntimeError("no model")

    skills.app.brain._chat = no_model

    async def scenario(ha):
        skills.route(CALLER, "7.2")
        await skills.call_ended({"call_id": "7.2", "outcome": "caller_hangup", "transcript": [
            {"role": "user", "content": "can I leave a message, the purple hammer thing, it's urgent"}]})
        await until(lambda: ha.sent)

    ha = with_ha(skills.app, scenario)
    assert len(skills.app.store.list_messages()) == 1
    title, text = ha.sent[0][1]["title"], ha.sent[0][1]["message"]
    assert title == "Urgent phone message" and text.startswith("Someone (***000) left a message.")
    assert "hammer" not in text


def test_a_message_pieced_together_after_the_call_is_not_quoted(tmp_path, monkeypatch):
    skills = ava(tmp_path, monkeypatch)

    async def model(*args, **kw):
        return {"tool_calls": [{"function": {"name": "take_message", "arguments": (
            '{"for_person": "Alex", "caller_name": "Jordan", "message": "the footy training moved to six"}')}}]}

    skills.app.brain._chat = model

    async def scenario(ha):
        skills.route(CALLER, "7.5")
        await skills.call_ended({"call_id": "7.5", "outcome": "caller_hangup", "transcript": [
            {"role": "user", "content": f"it's Jordan, can I leave a message, {WORDS}"}]})
        await until(lambda: ha.sent)

    ha = with_ha(skills.app, scenario)
    assert skills.app.store.list_messages()[0]["caller_name"] == "Jordan"  # the model's version was the one saved
    body = ha.sent[0][1]
    assert body["title"] == "Phone message for Alex" and body["message"].startswith("Someone (***000) left a message.")
    assert "footy" not in str(body) and "Jordan" not in str(body)


def test_a_voice_check_before_a_handover_or_a_missed_transfer_still_counts(tmp_path, monkeypatch):
    skills = ava(tmp_path, monkeypatch)
    skills.route(CALLER, "7.3")
    skills.calls["7.3"].checked = True
    skills.route(CALLER, "7.3")  # the same call, back from a transfer nobody answered
    assert skills.calls["7.3"].checked
    skills.calls["7.3"].voice_person = "Alex"
    skills.route(CALLER, "7.4", agent="concierge", from_uid="7.3")
    assert skills.calls["7.4"].checked


# ---- Block number --------------------------------------------------------------------------------------------
def button_of(ha):
    return ha.sent[0][1]["data"]["actions"][0]["action"]


def test_block_number_uses_the_dashboards_list_and_only_its_own_name_counts(tmp_path, caplog):
    app = alert_app(tmp_path)
    app.store.set_numbers("block", ["0400000009"])
    caplog.set_level(logging.INFO)

    async def scenario(ha):
        await leave(app, caller())
        await until(lambda: ha.sent)
        action = button_of(ha)
        for wrong in ("ATT_BLOCK_" + "0" * 32, action.lower(), action + "0", None, ["x"]):
            await ha.tap(wrong)
        await asyncio.sleep(0.1)
        assert app.store.numbers("block") == ["0400000009"]
        await ha.tap(action)
        await until(lambda: len(ha.sent) == 2)
        await until(app.block_listener.done)  # nothing left to listen for
        await until(lambda: not ha.open)

    ha = with_ha(app, scenario)
    assert app.store.numbers("block") == [CALLER, "0400000009"]
    assert app.guard.admit(caller(), app.numbers("block")) == "blocklist"
    service, body = ha.sent[1]
    assert service == "mobile_app_alexs_phone" and body["title"] == "Number blocked" and "***000" in body["message"]
    assert CALLER not in caplog.text and "footy" not in caplog.text


@pytest.mark.parametrize("over", [{"caller": ""}, {"caller": "103", "mode": "internal"}, {"caller": "103"},
                                  {"caller": "250"}, {"allowlisted": True}, {"voice_person": "Alex"}])
def test_no_button_for_numbers_that_must_not_be_blocked(tmp_path, over):
    _, body = one_alert(alert_app(tmp_path), caller(**over))
    assert "actions" not in body.get("data", {}) and "Press and hold" not in body["message"]


def test_allowlisted_and_household_numbers_cant_be_blocked(tmp_path):
    app = alert_app(tmp_path)
    assert app.can_block(CALLER)
    app.store.set_numbers("allow", ["+61400000000"])  # the same number written the other way
    assert not app.can_block(CALLER)
    app.store.set_numbers("allow", [])
    app.store.call_started("c9", CALLER, "outside", False)
    assert app.can_block(CALLER)
    app.store.call_ended("c9", "hangup", verified_by="voice+pin")  # a household member's own mobile
    assert not app.can_block(CALLER)
    app.store.db.close()  # can't tell: no
    assert not app.can_block("0400000001")


@pytest.mark.parametrize("over", [{"checked": True}, {"voice_person": "Alex"}])
def test_a_number_on_a_live_call_with_a_voice_check_cant_be_blocked(tmp_path, monkeypatch, over):
    app = ava(tmp_path, monkeypatch).app
    live = caller(caller="+61400000000", **over)
    for calls in (app.calls, app.skills.calls):
        calls["u9"] = live
        assert not app.can_block(CALLER) and app.can_block("0400000001")
        del calls["u9"]
        assert app.can_block(CALLER)
    app.skills.recent["u9"] = live  # just ended: the database may not have it yet
    assert app.can_block(CALLER) is ("voice_person" not in over)


def test_a_number_being_checked_since_is_refused_at_the_tap(tmp_path):
    app = alert_app(tmp_path)

    async def scenario(ha):
        await leave(app, caller())
        await until(lambda: ha.sent)
        app.calls["u9"] = caller(checked=True)  # from now on, someone on a call from it is being checked
        await ha.tap(button_of(ha))
        await until(lambda: len(ha.sent) == 2)

    ha = with_ha(app, scenario)
    assert app.store.numbers("block") == [] and ha.sent[1][1]["title"] == "Number not blocked"


def test_a_number_allowlisted_since_is_refused_at_the_tap(tmp_path):
    app = alert_app(tmp_path)

    async def scenario(ha):
        await leave(app, caller())
        await until(lambda: ha.sent)
        app.store.set_numbers("allow", [CALLER])
        await ha.tap(button_of(ha))
        await until(lambda: len(ha.sent) == 2)

    ha = with_ha(app, scenario)
    assert app.store.numbers("block") == [] and ha.sent[1][1]["title"] == "Number not blocked"


def test_alerts_share_one_listener_which_connects_again(tmp_path):
    app = alert_app(tmp_path)

    async def scenario(ha):
        await leave(app, caller())
        await leave(app, caller(caller="0400000001", call_id="c2"))
        await until(lambda: len(ha.sent) == 2)
        assert ha.connects == 1
        await ha.open[0].close()  # Home Assistant restarts
        await until(lambda: ha.connects == 2 and app.block_listening.is_set())
        await ha.tap(button_of(ha))
        await until(lambda: len(ha.sent) == 3)
        assert not app.block_listener.done()  # the other button is still out
        app.block_listener.cancel()  # shutdown
        await asyncio.gather(app.block_listener, return_exceptions=True)
        await until(lambda: not ha.open)

    with_ha(app, scenario)
    assert len(app.store.numbers("block")) == 1


def test_a_button_stops_working_after_its_time(tmp_path):
    app = alert_app(tmp_path)
    app.block_buttons = {"ATT_BLOCK_x": (CALLER, [], 0.0)}
    assert not app._buttons_out() and not app.block_buttons


def test_no_button_when_taps_cant_be_heard(tmp_path):
    app = alert_app(tmp_path, ha_timeout=0.3)

    async def scenario(ha):
        await leave(app, caller())
        await until(lambda: ha.sent)

    ha = with_ha(app, scenario, FakeHA(admin=False))
    assert "data" not in ha.sent[0][1] and not app.block_buttons


def test_the_listener_waits_longer_each_time_home_assistant_is_away(tmp_path, monkeypatch):
    app, naps = alert_app(tmp_path), []
    app.block_buttons = {"ATT_BLOCK_x": (CALLER, [], float("inf"))}

    def away():
        raise ConnectionRefusedError

    async def sleep(seconds):
        naps.append(seconds)
        if len(naps) == 8:
            app.block_buttons.clear()

    app._phone_taps = away
    monkeypatch.setattr(at.asyncio, "sleep", sleep)
    run(app._listen_for_blocks())
    assert naps == [1, 2, 4, 8, 16, 30, 30, 30]


def test_a_refused_token_delays_only_the_first_alert(tmp_path):
    app = alert_app(tmp_path, ha_timeout=0.5)

    async def scenario(ha):
        await leave(app, caller())
        await until(lambda: ha.sent)
        await until(app.block_listener.done)
        connects = ha.connects
        await leave(app, caller(caller="0400000001", call_id="c2"))
        await asyncio.sleep(0.2)  # well inside ha_timeout
        assert len(ha.sent) == 2 and ha.connects == connects

    with_ha(app, scenario, FakeHA(admin=False))


def test_home_assistant_down_loses_no_message_and_holds_nothing_up(tmp_path):
    app = alert_app(tmp_path, ha_url="http://127.0.0.1:9", ha_timeout=0.3)

    async def go():
        info = caller(WORDS, "it's urgent")
        app.call_started(info)
        await asyncio.wait_for(leave(app, info), 0.25)  # before any of Home Assistant's timeouts
        await asyncio.wait_for(app.call_ended(info, hung_up=True), 0.25)
        await until(lambda: not app.bg)  # and nothing is left trying

    run(go())
    assert [m["message"] for m in app.store.list_messages()] == ["the footy training moved to six"]
    assert not app.block_buttons


def test_the_setting_names_a_person_with_a_phone(tmp_path):
    from attendant_store import check_settings

    def put(changes):
        app.apply_settings(check_settings(changes))

    app = alert_app(tmp_path, message_alerts="", approval_notify={"Alex": "mobile_app_alexs_phone"})
    no_phone = 'message_alerts: Sam has no phone in approval_notify; add it there first, or use "" for off'
    for refused in ({"message_alerts": "Sam"}, {"message_alerts": "Sam", "approval_notify": {}}):
        with pytest.raises(ValueError) as err:
            put(refused)
        assert str(err.value) == no_phone and app.settings()["message_alerts"] == ""
    put({"message_alerts": "Sam", "approval_notify": {"Sam": "mobile_app_sams_phone"}})  # both at once, in any order
    assert app.settings()["message_alerts"] == "Sam"
    put({"message_alerts": ""})
    put({"message_alerts": "Sam"})  # the phone is there already
    with pytest.raises(ValueError, match="message_alerts must be text of up to 40 characters"):
        put({"message_alerts": True})

    assert not at.config_problems(app.cfg)
    assert no_phone in at.config_problems(at.Config({**app.cfg, "approval_notify": {}}))
    for bad in (True, None):
        problems = at.config_problems(at.Config({**app.cfg, "message_alerts": bad}))
        assert problems == ['message_alerts must be the name of a person with a phone in approval_notify, or "" for off']
    assert at.config_problems(at.Config({**app.cfg, "approval_notify": ["x"]}))  # reported, not a crash


def test_when_their_phone_is_removed_nobody_else_gets_those_messages(tmp_path):
    from attendant_store import check_settings

    app = alert_app(tmp_path)
    changes = check_settings({"approval_notify": {"Alex": "mobile_app_alexs_phone"}})
    app.apply_settings(changes)
    app.store.save_settings({"message_alerts": "Sam", **changes})

    async def scenario(ha):
        await leave(app, caller(), for_person="anyone")
        await leave(app, caller())
        await until(lambda: ha.sent)
        await asyncio.sleep(0.1)

    ha = with_ha(app, scenario)
    assert [(p, b["title"]) for p, b in ha.sent] == [("mobile_app_alexs_phone", "Phone message for Alex")]
    settings = make_voice_app(tmp_path).settings()  # a restart with it saved like that still starts, and shows it
    assert settings["message_alerts"] == "Sam" and "Sam" not in settings["approval_notify"]


def test_someone_who_left_the_directory_gets_no_alerts(tmp_path):
    app = alert_app(tmp_path)
    app.cfg["directory"] = {"103": "alex"}  # Sam, chosen in message_alerts, has left; a phone's name ignores case
    assert app.alert_phones("anyone") == app.alert_phones("") == app.alert_phones("Sam") == []
    assert app.alert_phones("Alex and Sam") == ["mobile_app_alexs_phone"]


def test_removing_someone_with_a_phone_from_the_directory(tmp_path):
    from attendant_store import check_settings

    app = alert_app(tmp_path)
    app.store.save_settings({"approval_notify": PHONES, "directory": {"103": "Kim"}})
    again = make_voice_app(tmp_path)  # a restart on the same database
    assert again.settings()["approval_notify"] == PHONES  # it starts, and keeps what was saved
    again.apply_settings(check_settings({"approval_notify": {**PHONES, "Kim": "mobile_app_kims_phone"}}))
    with pytest.raises(ValueError, match="Robin isn't a person in the directory"):
        again.apply_settings(check_settings({"approval_notify": {**PHONES, "Robin": "mobile_app_robins_phone"}}))


# ---- the service stopping while a message from the transcript is still waiting -----------------------------------
LEFT = [{"role": "user", "content": "It's Kim. Can I leave a message for Alex?"},
        {"role": "user", "content": "Please tell him the footy training moved to six."}]


@pytest.mark.parametrize("model_works", [True, False])
@pytest.mark.parametrize("stop", ["", "waiting", "with the model"])
def test_a_message_survives_the_service_stopping_after_the_call(tmp_path, monkeypatch, stop, model_works):
    skills, _ = skills_for(tmp_path, monkeypatch, approval_notify=PHONES, message_alerts="Sam",
                           messages_file=str(tmp_path / "messages.jsonl"))
    app, alerts, events = skills.app, [], []
    app.ha_token, stuck = "tok", asyncio.Event()

    async def notify(phones, payload):
        alerts.append((phones, payload["message"]))
        return True

    async def ha_event(info, stage, **extra):
        events.append(stage)

    async def chat(*args, **kw):
        if stop == "with the model" and not stuck.is_set():
            await stuck.wait()
        if not model_works:
            raise RuntimeError("no model")
        return {"tool_calls": [{"function": {"name": "take_message", "arguments": json.dumps(
            {"for_person": "Alex", "caller_name": "Kim", "message": "The footy training moved to six."})}}]}

    async def no_wait(_):
        await nap(0)

    nap = asyncio.sleep
    app._notify_phones, app.ha_event, app._block_button = notify, ha_event, no_button
    monkeypatch.setattr(app.brain, "_chat", chat)
    monkeypatch.setattr(app, "busy", lambda: int(stop == "waiting" and not stuck.is_set()))
    monkeypatch.setattr(at.asyncio, "sleep", no_wait)

    async def finish():
        while app.bg:  # a task may start another
            await asyncio.gather(*app.bg)
            await asyncio.sleep(0)  # a finished task leaves the set a moment later

    async def call():
        skills.route(CALLER, "70.1")
        await skills.call_ended({"call_id": "70.1", "caller_number": CALLER, "outcome": "caller_hangup",
                                 "transcript": LEFT})
        assert ["moved to six" in m["message"] for m in app.store.list_messages()] == [True]  # before anything else
        if stop == "with the model":
            for _ in range(20):
                await nap(0)
        if stop:  # run() cancels what is left, as a stop does
            return
        await finish()

    run(call())
    if stop:
        assert alerts == [] and "message" not in events
        stuck.set()

    async def start_again():
        again = at.Skills(app, "tok")
        again.finish_messages()
        await finish()
        again.finish_messages()  # and once more: there is nothing left to do
        await finish()

    run(start_again())
    [kept] = app.store.list_messages()
    assert (kept["caller_name"], kept["for_person"]) == (("Kim", "Alex") if model_works else ("", ""))
    assert kept["message"].startswith("(Not confirmed") is not model_works and kept["call_id"] == "70.1"
    assert len(alerts) == 1 and events.count("message") == 1 and "***000" in alerts[0][1]
    call_ = app.store.get_call("70.1")
    assert call_["outcome"] == "message" and call_["status"] == "done"
    lines = [json.loads(line) for line in (tmp_path / "messages.jsonl").read_text().splitlines()]
    assert [bool(line.get("updates_earlier")) for line in lines] == ([False, True] if model_works else [False])


def restart(tmp_path, monkeypatch, meanwhile, left=LEFT):
    """A call whose message is kept but not finished, then meanwhile(skills), then two restarts: (app, alerts)."""
    skills, _ = skills_for(tmp_path, monkeypatch, approval_notify=PHONES, message_alerts="Sam")
    app, alerts, nap = skills.app, [], asyncio.sleep
    app.ha_token = "tok"

    async def notify(phones, payload):
        alerts.append(payload["message"])
        return True

    async def chat(*args, **kw):
        return {"tool_calls": [{"function": {"name": "take_message", "arguments": json.dumps(
            {"for_person": "Alex", "caller_name": "Kim", "message": "The footy training moved to six."})}}]}

    app._notify_phones, app._block_button = notify, no_button
    monkeypatch.setattr(app.brain, "_chat", chat)
    monkeypatch.setattr(at.asyncio, "sleep", lambda s: nap(0))
    monkeypatch.setattr(app, "busy", lambda: 1)

    async def call():
        skills.route(CALLER, "71.1")
        if left is not LEFT:
            skills.calls["71.1"].agent = skills._message_agent()
        await skills.call_ended({"call_id": "71.1", "caller_number": CALLER, "transcript": left})
    run(call())
    assert len(app.store.get_state("unfinished_messages")) == 1 and alerts == []
    meanwhile(skills)
    monkeypatch.setattr(app, "busy", lambda: 0)

    async def start():
        at.Skills(app, "tok").finish_messages()
        while app.bg:
            await asyncio.gather(*app.bg)
            await asyncio.sleep(0)  # a finished task leaves the set a moment later
    run(start())
    run(start())
    return app, alerts


def test_a_kept_message_that_was_dealt_with_or_is_gone_is_left_alone(tmp_path, monkeypatch):
    def read(skills):
        skills.app.store.set_message_status(skills.app.store.list_messages()[0]["id"], "done")

    app, alerts = restart(tmp_path, monkeypatch, read)
    [kept] = app.store.list_messages("done")
    assert kept["message"].startswith("(Not confirmed") and alerts == []
    assert app.store.get_state("unfinished_messages") == []


@pytest.mark.parametrize("call_id, text", [(None, "someone else's"), ("71.1", "their second"), (None, None)])
def test_a_kept_message_never_lands_on_another_one(tmp_path, monkeypatch, call_id, text):
    def replace(skills):  # SQLite gives a deleted row's id to the next one
        store = skills.app.store
        [old] = store.list_messages()
        store.db.execute("DELETE FROM messages")
        assert store.message(call_id, {"message": text or old["message"], "caller_name": "Robin"}) == old["id"]

    app, alerts = restart(tmp_path, monkeypatch, replace)
    [other] = app.store.list_messages()
    assert other["caller_name"] == "Robin" and alerts == [] and app.store.get_state("unfinished_messages") == []


def test_a_message_read_while_the_model_works_on_it_is_left_alone_too(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    app, info = skills.app, at.CallInfo("71.2", caller=CALLER, call_id="71.2")
    app.call_started(info)
    app.keep_words(info, "their words")
    app.store.set_message_status(info.kept["id"], "done")
    sent = []
    app.alert_message = lambda *a: sent.append(a)

    async def save():
        await app.save_message(info, {"message": "better words", "caller_name": "Kim"})
    run(save())
    assert app.store.list_messages("done")[0]["message"] == "their words" and sent == []


BAD = [{"kept": {"id": 1}}, {"kept": {"id": 1, "message": "secret"}, "call": {"uuid": "a", "newer": 1}, "history": [],
                             "ended": 0}, "secret", None,
       {"kept": {"id": 1, "message": "secret"}, "call": {"uuid": "a", "flags": None}, "history": [], "ended": 0}]


def test_unreadable_entries_are_dropped_and_the_others_finished(tmp_path, monkeypatch, caplog):
    def spoil(skills):
        store = skills.app.store
        store.set_state("unfinished_messages", BAD + store.get_state("unfinished_messages"))
        skills.app.unfinished(at.CallInfo("x", kept={"id": 99, "message": "x"}))  # nor do they trip up a call ending

    app, alerts = restart(tmp_path, monkeypatch, spoil)
    assert app.store.list_messages()[0]["caller_name"] == "Kim" and len(alerts) == 1
    assert app.store.get_state("unfinished_messages") == [] and "secret" not in caplog.text


@pytest.mark.parametrize("junk", ["text", 5, {"a": 1}, BAD])
def test_unreadable_entries_never_stop_the_service_from_starting(tmp_path, monkeypatch, junk):
    skills, _ = skills_for(tmp_path, monkeypatch)
    skills.app.store.set_state("unfinished_messages", junk)

    async def start():
        skills.finish_messages()
    run(start())
    assert skills.app.store.get_state("unfinished_messages") == []


def test_the_other_unfinished_messages_stay_when_the_list_cant_be_read(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch)
    store, real = skills.app.store, skills.app.store.get_state
    store.set_state("unfinished_messages", [{"kept": {"id": 5}}])

    def broken(key):
        raise OSError("disk I/O error")

    monkeypatch.setattr(store, "get_state", broken)
    for entry in ({"kept": {"id": 99}}, None):
        skills.app.unfinished(at.CallInfo("x", kept={"id": 99, "message": "x"}), entry)
    assert real("unfinished_messages") == [{"kept": {"id": 5}}]


def test_a_kept_message_is_announced_even_if_it_wouldnt_be_kept_today(tmp_path, monkeypatch):
    def rename(skills):
        skills.cfg["ava_agents"] = {"message_only": "renamed"}

    app, alerts = restart(tmp_path, monkeypatch, rename, left=[
        {"role": "user", "content": "this is Kim here and the footy boots are ready at the club"}])
    assert len(alerts) == 1 and len(app.store.list_messages()) == 1
    assert app.store.get_state("unfinished_messages") == []


def test_a_message_waiting_for_the_model_is_kept_even_without_the_database(tmp_path, monkeypatch):
    skills, _ = skills_for(tmp_path, monkeypatch, messages_file=str(tmp_path / "messages.jsonl"))
    skills.app.store = None
    info = at.CallInfo("70.2", caller=CALLER, call_id="70.2")
    skills.keep_words(info, [{"role": "caller", "text": t["content"]} for t in LEFT], 0.0)
    assert "moved to six" in (tmp_path / "messages.jsonl").read_text()


# ---- the daily summary of refused callers ----------------------------------------------------------------------
def refused_calls(tmp_path, monkeypatch, **over):
    """An app whose AVA skills have refused 0400000001 twice (blocked) and a withheld number once (too many)."""
    skills, _ = skills_for(tmp_path, monkeypatch, **{
        "approval_notify": PHONES, "message_alerts": "Sam", "blocked_summary": "18:00", "max_calls_per_hour": 1, **over})
    app, sent = skills.app, []
    app.ha_token = "tok"
    app.store.set_numbers("block", ["0400000001"])
    for uid, number in (("90.1", "0400000001"), ("90.2", "0400000001"), ("90.3", ""), ("90.4", ""),
                        ("90.5", "0400000002")):
        skills.route(number, uid)

    async def notify(phones, payload):
        sent.append((phones, payload))
        return app.ha_token == "tok"

    app._notify_phones = notify
    return app, sent


def test_the_summary_lists_refused_callers_once_with_three_digits(tmp_path, monkeypatch):
    app, sent = refused_calls(tmp_path, monkeypatch)
    call = app.store.get_call("90.1")
    assert (call["status"], call["outcome"], call["flags"]) == ("done", "hangup", ["blocked:blocklist"])
    app.ha_token = "refused"
    run(app.send_blocked_summary())  # it didn't get through: the next one has them still
    app.ha_token = "tok"
    run(app.send_blocked_summary())
    phones, payload = sent[-1]
    assert phones == ["mobile_app_sams_phone"] and payload == {
        "title": "3 calls refused", "message": "***001: 2 calls, on the block list\nwithheld number: too many calls"}
    run(app.send_blocked_summary())  # nothing new
    assert len(sent) == 2 and "0400" not in str(sent)


def test_a_call_cut_off_after_the_summary_is_in_the_next_and_none_is_there_twice(tmp_path, monkeypatch):
    app, sent = refused_calls(tmp_path, monkeypatch)
    app.store.call_started("93.1", "0400000300", "outside", False)
    run(app.send_blocked_summary())
    app.store.call_ended("93.1", "hangup", flags=["refused_strikes"])
    app.store.call_ended("90.1", "hangup", flags=["blocked:blocklist"])  # its report came after all
    run(app.send_blocked_summary())
    run(app.send_blocked_summary())
    assert [p["message"] for _, p in sent[1:]] == ["***300: ended for abuse"]


def test_a_caller_cut_off_for_abuse_is_in_the_summary_and_a_long_list_is_cut_short(tmp_path, monkeypatch):
    app, sent = refused_calls(tmp_path, monkeypatch)
    for n in range(7):
        app.store.call_started(f"91.{n}", f"040000010{n}", "outside", False)
        app.store.call_ended(f"91.{n}", "hangup", flags=["abuse", "refused_strikes"])
    app.store.call_started("92.1", "0400000200", "outside", False)
    app.store.call_ended("92.1", "hangup", flags=["house_refused", "voice_failed"])  # refused something, not cut off
    run(app.send_blocked_summary())
    lines = sent[0][1]["message"].splitlines()
    assert sent[0][1]["title"] == "10 calls refused" and lines[0] == "***001: 2 calls, on the block list"
    assert "***102: ended for abuse" in lines and lines[-1] == "and 4 more on the dashboard" and len(lines) == 6


@pytest.mark.parametrize("when, sends", [("18:00", True), ("18:01", False), ("", False)])
def test_the_summary_goes_out_at_its_time_and_is_off_by_default(tmp_path, monkeypatch, when, sends):
    assert at.DEFAULTS["blocked_summary"] == ""
    app, sent = refused_calls(tmp_path, monkeypatch, blocked_summary=when)

    class Clock(at.dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 23, 18, 0, 30, tzinfo=tz)

    naps, nap = [], asyncio.sleep

    async def sleep(seconds):
        naps.append(seconds)
        if len(naps) > 3:
            app.store = None  # stops it
        await nap(0)

    monkeypatch.setattr(at.dt, "datetime", Clock)
    monkeypatch.setattr(at.asyncio, "sleep", sleep)
    run(app.blocked_summaries())
    assert len(sent) == sends


def test_the_summary_time_is_checked():
    from attendant_store import check_settings

    assert check_settings({"blocked_summary": ""}) and check_settings({"blocked_summary": "18:00"})
    with pytest.raises(ValueError):
        check_settings({"blocked_summary": "6pm"})
    cfg = at.load_config(None)
    cfg["blocked_summary"] = "6pm"
    assert any("blocked_summary" in p for p in at.config_problems(cfg))
