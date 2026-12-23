"""Settings from the dashboard, other homes' tokens, restart, and asking the updater to install a release."""
from __future__ import annotations

import asyncio
import json
import stat

import pytest

import attendant as at
from attendant_store import RESTART_SETTINGS, check_settings, make_api


def app_for(tmp_path, **over):
    cfg = at.load_config(None)
    cfg["db_file"] = str(tmp_path / "data" / "attendant.db")
    cfg["recordings_dir"] = str(tmp_path / "rec")
    cfg["messages_file"] = str(tmp_path / "m.jsonl")
    cfg["calls_file"] = str(tmp_path / "c.jsonl")
    cfg["updater_dir"] = str(tmp_path / "updater")
    cfg.update(over)
    return at.App(cfg, load_models=False)


def test_new_settings_are_checked():
    good = check_settings({
        "household": "  the Example household ", "home_name": "", "directory": {"103": "Alex", "101": "the kitchen"},
        "operator_ext": "", "internal_requires_directory": True, "greeting": "Hi, you've reached {household}.",
        "pronunciations": {"Example": "ɪɡzˈæmpəl"}, "voice_threshold": 0.55, "voice_max_fails": 3,
        "voice_enrol_minutes": 3, "voice_enrol_dial": "#0 004 900 #", "llm_url": "http://127.0.0.1:8081/v1",
        "llm_model": "qwen3", "llm_slot": 0, "whisper_model": "large-v3-turbo", "tts_speed": 0.95,
        "retention_days": 90,
        "other_homes": [{"key": "beach", "name": "the beach house", "ha_url": "http://100.64.0.2"}],
    })
    assert good["household"] == "the Example household"
    assert list(good["directory"]) == ["101", "103"]  # sorted
    assert good["other_homes"][0]["ha_token_file"].endswith("/homes/beach.token")
    bad = [
        {"household": ""}, {"household": "x" * 81}, {"household": "a\x00b"}, {"directory": {"1": "x"}},
        {"directory": {"103": ""}}, {"directory": ["103"]}, {"operator_ext": "abc"},
        {"pronunciations": {"two words": "x"}}, {"voice_threshold": 0.99}, {"voice_threshold": True},
        {"voice_max_fails": 0}, {"voice_enrol_dial": "call me"}, {"llm_url": "ftp://x"}, {"llm_slot": 99},
        {"whisper_model": "tiny-from-the-internet"}, {"retention_days": 1},
        {"other_homes": [{"key": "Beach!", "name": "", "ha_url": "x"}]}, {"other_homes": "beach"},
    ]
    for b in bad:
        with pytest.raises(ValueError):
            check_settings(b)


def test_tokens_are_never_accepted_in_settings():
    got = check_settings({"other_homes": [{"key": "beach", "name": "the beach house", "ha_url": "http://100.64.0.2",
                                           "token": "secret-secret-secret-secret"}]})
    assert "token" not in got["other_homes"][0]


def test_directory_change_is_live(tmp_path):
    app = app_for(tmp_path, directory={"103": "Alex"})
    app.apply_settings(check_settings({"directory": {"103": "Alex", "104": "Sam"}}))
    assert "104: Sam" in app.brain.static_prompt()
    assert app.voice.people() == {"Alex": "103", "Sam": "104"}


def test_home_token_from_the_dashboard(tmp_path):
    app = app_for(tmp_path)
    app.apply_settings(check_settings({"other_homes": [
        {"key": "beach", "name": "the beach house", "ha_url": "http://100.64.0.2"}]}))
    assert app.homes == {} and app.homes_status()[0]["token_set"] is False
    with pytest.raises(ValueError):
        app.set_home_token("beach", "short")
    with pytest.raises(KeyError):
        app.set_home_token("moon", "x" * 40)
    app.set_home_token("beach", "eyJhbGciOi.JIUzI1NiIs-_" + "x" * 30)
    path = tmp_path / "data" / "homes" / "beach.token"
    assert path.is_file() and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert "beach" in app.homes and app.homes_status()[0]["token_set"] is True
    assert "token" not in json.dumps(app.homes_status()).replace("token_set", "")
    assert "home" in app.house_tool["function"]["parameters"]["properties"]
    app.set_home_token("beach", None)
    assert not path.exists() and app.homes == {}


def test_home_in_config_file_uses_saved_token(tmp_path):
    """A home listed in the config file without ha_token_file finds a token saved from the dashboard."""
    homes = tmp_path / "data" / "homes"
    homes.mkdir(parents=True)
    (homes / "beach.token").write_text("eyJhbGciOi.JIUzI1NiIs-_" + "x" * 30 + "\n")
    app = app_for(tmp_path, other_homes=[{"key": "beach", "name": "the beach house", "ha_url": "http://100.64.0.2"}])
    app.load_homes()
    assert "beach" in app.homes


def test_restart_needed_and_refused_during_a_call(tmp_path):
    app = app_for(tmp_path)
    assert app.status()["restart_needed"] == []
    app.apply_settings(check_settings({"whisper_model": "distil-large-v3"}))
    assert app.status()["restart_needed"] == ["whisper_model"] and "whisper_model" in RESTART_SETTINGS
    app.guard.active = 1
    with pytest.raises(RuntimeError):
        app.restart()


def test_install_request(tmp_path):
    app = app_for(tmp_path)
    with pytest.raises(FileNotFoundError):
        app.install_status()  # no updater installed
    (tmp_path / "updater").mkdir()
    assert app.install_status() == {"state": "idle"} and app.status()["updater"] is True
    for comp, ver in (("kernel", "1.0.0"), ("engine", "1.0"), ("engine", "../1.0.0")):
        with pytest.raises(ValueError):
            app.install(comp, ver)
    got = app.install("dashboard", "0.5.0")
    req = json.loads((tmp_path / "updater" / "request.json").read_text())
    assert got["state"] == "queued" and req["component"] == "dashboard" and req["version"] == "0.5.0"
    assert app.install_status()["state"] == "queued"
    with pytest.raises(RuntimeError):
        app.install("engine", "0.3.0")  # one at a time
    (tmp_path / "updater" / "request.json").unlink()
    (tmp_path / "updater" / "status.json").write_text(json.dumps({"state": "done", "component": "dashboard"}))
    assert app.install_status()["state"] == "done"
    app.guard.active = 1
    with pytest.raises(RuntimeError):
        app.install("engine", "0.3.0")  # never mid-call


def test_api_routes(tmp_path):
    from aiohttp.test_utils import TestClient, TestServer

    app = app_for(tmp_path)
    (tmp_path / "updater").mkdir()
    app.apply_settings(check_settings({"other_homes": [
        {"key": "beach", "name": "the beach house", "ha_url": "http://100.64.0.2"}]}))
    api = make_api(app.store, "t0ken", app.status, app.settings, app.apply_settings, engine=app)

    async def go():
        async with TestClient(TestServer(api)) as c:
            h = {"Authorization": "Bearer t0ken"}
            assert (await c.get("/api/v1/homes")).status == 401
            homes = await (await c.get("/api/v1/homes", headers=h)).json()
            assert homes[0]["key"] == "beach" and homes[0]["token_set"] is False
            r = await c.put("/api/v1/homes/beach/token", json={"token": "x" * 40}, headers=h)
            assert r.status == 200 and (await r.json())[0]["token_set"] is True
            assert (await c.put("/api/v1/homes/moon/token", json={"token": "x" * 40}, headers=h)).status == 404
            assert (await c.put("/api/v1/homes/beach/token", json={"token": 5}, headers=h)).status == 400
            r = await c.post("/api/v1/updates/install", json={"component": "engine", "version": "9.9.9"}, headers=h)
            assert r.status == 200
            r = await c.post("/api/v1/updates/install", json={"component": "engine", "version": "9.9.9"}, headers=h)
            assert r.status == 409
            assert (await (await c.get("/api/v1/updates/install", headers=h)).json())["state"] == "queued"
            r = await c.put("/api/settings", json={"household": "the Test household", "llm_slot": 1}, headers=h)
            got = await r.json()
            assert got["household"] == "the Test household" and got["llm_slot"] == 1
            assert app.cfg["household"] == "the Test household"
            app.guard.active = 1
            assert (await c.post("/api/v1/restart", headers=h)).status == 409

    asyncio.run(go())


def test_a_live_ava_call_counts_as_busy_until_it_goes_stale(tmp_path):
    app = app_for(tmp_path)
    (tmp_path / "updater").mkdir()

    class Skills:  # stands in for the AVA skills server: one call routed, no end-of-call webhook yet
        calls, tap = {"1.1": at.CallInfo("1.1", caller="0400000000")}, None

    app.skills = Skills()
    assert app.busy() == 1 and app.status()["active_calls"] == 1
    with pytest.raises(RuntimeError):
        app.restart()
    with pytest.raises(RuntimeError):
        app.install("engine", "0.3.0")
    Skills.calls["1.1"].created -= at.AVA_CALL_STALE_S + 1  # its webhook never came: not busy for ever
    assert app.busy() == 0


def test_an_update_cut_off_by_a_power_cut_doesnt_block_the_next(tmp_path):
    (tmp_path / "updater").mkdir()
    app = app_for(tmp_path)
    status = tmp_path / "updater" / "status.json"
    status.write_text(json.dumps({"state": "running", "component": "engine", "version": "9.9.9",
                                  "started_at": at.time.time() - 600}))
    with pytest.raises(RuntimeError):
        app.install("engine", "9.9.9")  # still within the time an update may take
    status.write_text(json.dumps({"state": "running", "component": "engine", "version": "9.9.9",
                                  "started_at": at.time.time() - 3600}))
    assert app.install_status()["state"] == "failed" and "part-way" in app.install_status()["message"]
    assert app.install("engine", "9.9.9")["state"] == "queued"
