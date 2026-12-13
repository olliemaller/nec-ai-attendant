"""0.12.1: the dashboard can see and change everything voice ID and phone approval do: security settings, the
security log, lockouts, the phones Home Assistant knows and a test approval."""
from __future__ import annotations

import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import attendant as at
from attendant_store import check_settings, make_api
from test_approval import FakeHA
from test_voice import enrol_alex, make_voice_app

H = {"Authorization": "Bearer t0ken"}


def api_for(app):
    return make_api(app.store, "t0ken", app.status, app.settings, app.apply_settings, voice=app.voice, engine=app)


def run_api(app, go):
    async def main():
        async with TestClient(TestServer(api_for(app))) as c:
            await go(c)

    asyncio.run(main())


def test_security_settings_are_checked():
    good = check_settings({"voice_two_factor": ["who_is_home", "house"], "voice_challenge_rounds": 2,
                           "voice_answer_start_within": 0, "approval_required": True, "approval_timeout": 45,
                           "approval_notify": {"Sam": "notify.mobile_app_sams_phone"}})
    assert good["voice_two_factor"] == ["house", "who_is_home"]  # in a fixed order, no duplicates
    assert good["approval_notify"] == {"Sam": "mobile_app_sams_phone"}
    assert check_settings({"voice_two_factor": []})["voice_two_factor"] == []
    for bad in ({"voice_two_factor": ["house", "garage"]}, {"voice_two_factor": "house"},
                {"voice_challenge_rounds": 0}, {"voice_challenge_rounds": 4}, {"voice_answer_start_within": 9},
                {"approval_timeout": 5}, {"approval_timeout": 600}, {"approval_required": "yes"},
                {"approval_notify": {"Sam": "mobile app"}}, {"approval_notify": {"Sam": 5}},
                {"approval_notify": ["Sam"]}, {"approval_notify": {"": "mobile_app_sams_phone"}}):
        with pytest.raises(ValueError):
            check_settings(bad)


def test_settings_api_changes_security_settings_and_logs_it(tmp_path):
    app = make_voice_app(tmp_path)

    async def go(c):
        body = {"approval_notify": {"Sam": "mobile_app_sams_phone"}, "voice_two_factor": ["house"]}
        assert (await c.put("/api/settings", json=body)).status == 401  # only with the dashboard's token
        r = await c.put("/api/settings", json={"approval_notify": {"Nobody": "mobile_app_x"}}, headers=H)
        assert r.status == 400 and "directory" in (await r.json())["error"]
        assert (await c.put("/api/settings", json={"voice_challenge_rounds": 7}, headers=H)).status == 400
        got = await (await c.put("/api/settings", json=body, headers=H)).json()
        assert got["approval_notify"] == {"Sam": "mobile_app_sams_phone"} and got["voice_two_factor"] == ["house"]
        assert at.approval_target(app.cfg, "sam") == "mobile_app_sams_phone"
        log = await (await c.get("/api/v1/security", headers=H)).json()
        assert log[0]["kind"] == "settings_changed"
        assert log[0]["action"] == "voice_two_factor, approval_notify" and "mobile_app" not in log[0]["action"]
        # The same values again change nothing, so they log nothing; other settings never log.
        await c.put("/api/settings", json={**body, "greeting": "Hello."}, headers=H)
        assert len(await (await c.get("/api/v1/security", headers=H)).json()) == 1

    run_api(app, go)
    assert app.store.overrides()["approval_notify"] == {"Sam": "mobile_app_sams_phone"}  # kept over a restart


def test_security_log_keeps_events_with_paging_and_filters(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    info = at.CallInfo("u1", caller="0400000000", call_id="c1", voice_person="Alex")

    async def alerts():
        at.security_alert(app, info, "voice_failed", "Alex", "verify")
        at.security_alert(app, info, "pin_failed", "Alex", "house")
        at.security_alert(app, info, "pin_failed", "Sam", "messages")
        at.security_alert(app, at.CallInfo("t", test=True), "pin_failed", "Sam")  # a test call: not kept

    asyncio.run(alerts())

    async def go(c):
        assert (await c.get("/api/v1/security")).status == 401
        rows = await (await c.get("/api/v1/security", headers=H)).json()
        assert [r["kind"] for r in rows] == ["pin_failed", "pin_failed", "voice_failed"]  # newest first, no test call
        assert rows[0]["caller"] == "***000" and rows[0]["call_id"] == "c1" and "0400000000" not in str(rows)
        page = await (await c.get("/api/v1/security?limit=1", headers=H)).json()
        older = await (await c.get(f"/api/v1/security?limit=5&before={page[0]['id']}", headers=H)).json()
        assert len(page) == 1 and [r["id"] for r in older] == [r["id"] for r in rows[1:]]
        assert len(await (await c.get("/api/v1/security?kind=pin_failed&person=Alex", headers=H)).json()) == 1
        assert (await c.get("/api/v1/security?kind=nonsense", headers=H)).status == 400
        assert (await c.get("/api/v1/security?limit=x", headers=H)).status == 400

    run_api(app, go)


def test_unlock_clears_a_lockout_and_is_logged(tmp_path):
    app = make_voice_app(tmp_path, voice_max_fails=2)
    enrol_alex(app, pin="4729")
    for _ in range(2):
        app.store.log_voice_check("c1", "Alex", "pin", None, False, "wrong PIN")
    assert app.voice.locked("Alex", "pin")
    person = next(p for p in app.voice.summary()["people"] if p["person"] == "Alex")
    assert person["locked"] and person["locks"] == {"voice": False, "pin": True}

    async def go(c):
        assert (await c.delete("/api/v1/voice/people/Alex/lockout")).status == 401
        assert (await c.delete("/api/v1/voice/people/Nobody/lockout", headers=H)).status == 404
        assert (await c.delete("/api/v1/voice/people/alex/lockout", headers=H)).status == 200
        log = await (await c.get("/api/v1/security?kind=unlocked", headers=H)).json()
        assert log[0]["person"] == "Alex"

    run_api(app, go)
    assert not app.voice.locked("Alex", "pin")
    app.store.log_voice_check("c2", "Alex", "pin", None, False, "wrong PIN")  # counting starts again from the unlock
    assert not app.voice.locked("Alex", "pin")


def test_voice_summary_has_rounds_recent_checks_and_the_approving_phone(tmp_path):
    app = make_voice_app(tmp_path, voice_challenge_rounds=2, approval_notify={"Alex": "mobile_app_alexs_phone"})
    enrol_alex(app)
    app.store.call_started("c1", "0400000000", "outside", False)
    app.store.log_voice_check("c1", "Alex", "voice", 0.71, True, "ok", 1)
    app.store.log_voice_check("c1", "Alex", "voice", 0.69, True, "ok", 2)
    app.store.log_voice_check("c9", "Sam", "voice", 0.2, False, "voice didn't match", 1)
    app.store.call_ended("c1", "hangup", verified_by="voice+pin+app")
    v = app.voice.summary()
    assert v["rounds"] == 2 and v["answer_start_within"] == 2.0 and v["max_fails"] == 3
    alex = next(p for p in v["people"] if p["person"] == "Alex")
    assert alex["approve_on"] == "mobile_app_alexs_phone"
    assert [c["round"] for c in alex["recent_checks"]] == [2, 1]
    assert alex["recent_checks"][0]["verified_by"] == "voice+pin+app"
    sam = next(p for p in v["people"] if p["person"] == "Sam")
    assert sam["approve_on"] is None and len(sam["recent_checks"]) == 1
    assert app.store.call_summary("c1")["verified_by"] == "voice+pin+app"


def test_call_end_records_how_the_caller_was_verified(tmp_path):
    app = make_voice_app(tmp_path)
    info = at.CallInfo("u1", caller="0400000000", call_id="c2", voice_person="Alex", verified_by="voice+pin")
    app.call_started(info)
    asyncio.run(app.call_ended(info, hung_up=True))
    assert app.store.call_summary("c2")["verified_by"] == "voice+pin"
    assert app.store.list_calls()[0]["verified_by"] == "voice+pin"


async def serve_ha(ha, services):
    server = web.Application()
    server.router.add_get("/api/websocket", ha.websocket)
    server.router.add_post("/api/services/notify/{service}", ha.notify)

    async def get_services(_):
        return web.json_response(services)

    server.router.add_get("/api/services", get_services)
    runner = web.AppRunner(server)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, runner.addresses[0][1]


def test_approval_phones_and_a_test_approval(tmp_path):
    app = make_voice_app(tmp_path, approval_notify={"Alex": "mobile_app_alexs_phone"}, approval_timeout=15)
    enrol_alex(app)
    ha = FakeHA(lambda actions: [actions[0]])  # Approve
    services = [{"domain": "notify", "services": {"mobile_app_alexs_phone": {}, "mobile_app_sams_phone": {},
                                                  "family_group": {}}},
                {"domain": "light", "services": {"turn_on": {}}}]

    async def main():
        runner, port = await serve_ha(ha, services)
        app.cfg["ha_url"], app.ha_token = f"http://127.0.0.1:{port}", "tok"
        try:
            async with TestClient(TestServer(api_for(app))) as c:
                assert (await c.get("/api/v1/approval/services")).status == 401
                got = await (await c.get("/api/v1/approval/services", headers=H)).json()
                assert got == {"services": ["mobile_app_alexs_phone", "mobile_app_sams_phone"]}
                assert (await c.post("/api/v1/approval/test", json={"person": "Alex"})).status == 401
                r = await c.post("/api/v1/approval/test", json={"person": "alex"}, headers=H)
                assert r.status == 200 and (await r.json()) == {"result": "approved"}
                r = await c.post("/api/v1/approval/test", json={"person": "Sam"}, headers=H)
                assert r.status == 400 and "no phone" in (await r.json())["error"]
                assert (await c.post("/api/v1/approval/test", json={}, headers=H)).status == 400
                app.ha_token = ""
                assert (await c.get("/api/v1/approval/services", headers=H)).status == 502
        finally:
            await runner.cleanup()

    asyncio.run(main())
    service, body, _ = ha.sent[0]
    assert service == "mobile_app_alexs_phone" and body["title"].startswith("Test")
    assert "nothing happens" in body["message"] and "passed your voice check" not in body["message"]
    assert app.store.security_events() == []  # a test logs no security event and unlocks nothing


def test_a_voice_check_that_heard_nothing_doesnt_count_towards_the_lockout(tmp_path):
    # The system missing an answer (once, a filler hid it) isn't the person failing: only real misses lock them out.
    app = make_voice_app(tmp_path, voice_max_fails=2)
    enrol_alex(app, pin="4729")
    for _ in range(3):
        app.store.log_voice_check("c1", "Alex", "voice", 0.07, False, "nothing heard")
    assert not app.voice.locked("Alex", "voice")
    for _ in range(2):
        app.store.log_voice_check("c1", "Alex", "voice", 0.4, False, "voice didn't match")
    assert app.voice.locked("Alex", "voice")
