"""0.19.0: the health page's checks of every part a call depends on."""
from __future__ import annotations

import asyncio

import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer

import attendant as at
from attendant_store import make_api
from test_voice import make_voice_app

H = {"Authorization": "Bearer t0ken"}


class Tap:
    connected = True
    state = "online"

    async def _req(self, method, path, **params):
        assert (method, path) == ("GET", "/endpoints/PJSIP/pbx-trunk")
        return {"state": self.state}


def set_up(app, answers):
    """An app whose AVA and Home Assistant give these answers: {url: status, or an exception}."""
    seen = []

    def handle(request):
        seen.append((str(request.url), request.headers.get("Authorization")))
        got = answers[str(request.url)]
        if isinstance(got, Exception):
            raise got
        return httpx.Response(got)

    app.cfg.update(ava_health_url="http://192.0.2.10/ava/", phone_line="PJSIP/pbx-trunk", ha_url="http://192.0.2.20")
    app.ha_token = "ha-token"
    app.skills = at.Skills(app, "s" * 32)
    app.skills.tap = Tap()
    app.health_http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return seen


UP = {"http://192.0.2.10/ava/engine": 200, "http://192.0.2.10/ava/speech": 200, "http://192.0.2.10/ava/llm": 200,
      "http://192.0.2.20/api/": 200}


def test_every_part_is_checked(tmp_path):
    app = make_voice_app(tmp_path)
    seen = set_up(app, UP)

    async def go():
        api = make_api(app.store, "t0ken", app.status, app.settings, app.apply_settings, engine=app)
        async with TestClient(TestServer(api)) as c:
            assert (await c.get("/api/v1/health")).status == 401
            return await (await c.get("/api/v1/health", headers=H)).json()

    parts = asyncio.run(go())["parts"]
    assert [p["key"] for p in parts] == ["line", "ava", "speech", "llm", "home_assistant"]
    assert all(p["ok"] and p["ms"] is not None and p["since"] is None for p in parts)
    assert [u for u, token in seen if token] == ["http://192.0.2.20/api/"]  # HA's token goes to HA only


@pytest.mark.parametrize("broken", [503, 401, 302, httpx.ConnectError("refused")])
def test_a_part_that_is_down_keeps_its_first_time(tmp_path, broken):
    app = make_voice_app(tmp_path)
    answers = {**UP, "http://192.0.2.10/ava/speech": broken}
    set_up(app, answers)
    app.skills.tap.state = "offline"

    async def go():
        first = {p["key"]: p for p in await app.health()}
        assert [k for k, p in first.items() if not p["ok"]] == ["line", "speech"]
        assert first["speech"]["ms"] is None and first["speech"]["since"]
        app.down_since["speech"] -= 600
        earlier = {p["key"]: p for p in await app.health()}["speech"]["since"]
        assert earlier < first["speech"]["since"]
        assert {p["key"]: p for p in await app.health()}["speech"]["since"] == earlier
        answers["http://192.0.2.10/ava/speech"] = 200
        assert {p["key"]: p for p in await app.health()}["speech"]["ok"]
        assert "speech" not in app.down_since

    asyncio.run(go())


def test_a_part_that_hangs_does_not_hold_up_the_rest(tmp_path, monkeypatch):
    app = make_voice_app(tmp_path)
    set_up(app, UP)
    monkeypatch.setattr(at, "HEALTH_TIMEOUT", 0.05)

    async def hang(*_, **__):
        await asyncio.sleep(30)

    app.skills.tap._req = hang
    parts = {p["key"]: p["ok"] for p in asyncio.run(app.health())}
    assert parts == {"line": False, "ava": True, "speech": True, "llm": True, "home_assistant": True}


def test_parts_not_set_up_are_left_out(tmp_path):
    app = make_voice_app(tmp_path)
    app.ha_token, app.skills = "", None
    assert asyncio.run(app.health()) == []


def test_the_minute_check_survives_an_error(tmp_path, monkeypatch):
    app = make_voice_app(tmp_path)
    calls = []

    async def health():
        calls.append(1)
        raise RuntimeError("boom")

    async def go():
        real = asyncio.sleep
        monkeypatch.setattr(at.asyncio, "sleep", lambda _s: real(0))
        task = asyncio.create_task(app.watch_health())
        for _ in range(10):
            await real(0)
        assert not task.done() and len(calls) > 1
        task.cancel()

    app.health = health
    asyncio.run(go())


def test_the_settings_are_checked():
    for bad in ({"ava_health_url": "192.0.2.10"}, {"phone_line": "PJSIP/../x y"}, {"phone_line": "trunk"}):
        assert any(next(iter(bad)) in p for p in at.config_problems(at.Config({**at.DEFAULTS, **bad}))), bad
