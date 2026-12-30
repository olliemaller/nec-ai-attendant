"""The root updater: request checks, checksum, safe unpack, install and roll-back (systemctl and pip faked)."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile

import pytest

import updater as up


@pytest.fixture
def env(tmp_path, monkeypatch):
    state, backups, app, units = tmp_path / "state", tmp_path / "backups", tmp_path / "opt", tmp_path / "units"
    for d in (state, backups, app, units):
        d.mkdir()
    conf = tmp_path / "engine.json"
    db = tmp_path / "attendant.db"
    import sqlite3

    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE t (x)")
    conf.write_text(json.dumps({"db_file": str(db), "api_token": "t"}))
    monkeypatch.setattr(up, "STATE", state)
    monkeypatch.setattr(up, "BACKUPS", backups)
    monkeypatch.setattr(up, "ENGINE_CONF", conf)
    monkeypatch.setattr(up, "UNITS", units)
    comp = dict(up.COMPONENTS["engine"], dir=app)
    monkeypatch.setitem(up.COMPONENTS, "engine", comp)
    for f in comp["files"]:
        (app / f).write_text(f"old {f}\n")
    calls = []
    monkeypatch.setattr(up, "sh", lambda run, *cmd, **kw: calls.append(cmd) or "")
    monkeypatch.setattr(up.subprocess, "run", lambda cmd, **kw: calls.append(tuple(cmd)))
    monkeypatch.setattr(up, "wait_for_quiet", lambda run: None)
    return {"state": state, "app": app, "backups": backups, "units": units, "calls": calls}


def release(version: str, files: dict[str, str], bad_sum: bool = False, extra: tuple = ()) -> dict[str, bytes]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"nec-ai-attendant/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for info in extra:
            tar.addfile(info, io.BytesIO(b"x"))
    blob = buf.getvalue()
    digest = "0" * 64 if bad_sum else hashlib.sha256(blob).hexdigest()
    rel = {"assets": [{"name": "nec-ai-attendant.tar.gz", "browser_download_url": "https://dl/tar"},
                      {"name": "SHA256SUMS", "browser_download_url": "https://dl/sums"}]}
    return {f"https://api.github.com/repos/olliemaller/nec-ai-attendant/releases/tags/v{version}":
            json.dumps(rel).encode(), "https://dl/tar": blob,
            "https://dl/sums": f"{digest}  nec-ai-attendant.tar.gz\n".encode()}


def new_files(version: str) -> dict[str, str]:
    return {"attendant.py": f"new {version}\n", "attendant_store.py": "new store\n", "voiceid.py": "new voice\n",
            "updater.py": "new updater\n", "requirements.txt": "old requirements.txt\n",
            "nec-ai-attendant.service": "[Service]\n"}


def test_request_is_checked(env):
    (env["state"] / "request.json").write_text(json.dumps({"component": "kernel", "version": "1.0.0"}))
    with pytest.raises(up.Failed):
        up.take_request()
    assert not (env["state"] / "request.json").exists()
    (env["state"] / "request.json").write_text(json.dumps({"component": "engine", "version": "1.0.0; rm -rf /"}))
    with pytest.raises(up.Failed):
        up.take_request()
    (env["state"] / "request.json").write_text(json.dumps({"component": "engine", "version": "0.3.0"}))
    assert up.take_request() == ("engine", "0.3.0")
    assert up.take_request() is None
    (env["state"] / "request.json").write_text("[]")
    with pytest.raises(up.Failed):
        up.take_request()


def test_status_and_log_dont_follow_links(env, tmp_path):
    victim = tmp_path / "victim"
    victim.write_text("keep")
    for name in ("updater.log", "status.json.tmp"):
        (env["state"] / name).symlink_to(victim)
    run = up.Run("engine", "0.3.0")
    run.step("hello")
    run.finish("done", "ok")
    assert victim.read_text() == "keep"
    assert json.loads((env["state"] / "status.json").read_text())["state"] == "done"
    assert not (env["state"] / "updater.log").is_symlink()


def test_install_and_health(env, monkeypatch):
    urls = release("0.3.0", new_files("0.3.0"))
    monkeypatch.setattr(up, "fetch", lambda url, limit=0: urls[url])
    monkeypatch.setattr(up, "healthy", lambda name, version, wait_s=0: True)
    (env["state"] / "request.json").write_text(json.dumps({"component": "engine", "version": "0.3.0"}))
    assert up.main() == 0
    status = json.loads((env["state"] / "status.json").read_text())
    assert status["state"] == "done" and status["version"] == "0.3.0"
    assert (env["app"] / "attendant.py").read_text() == "new 0.3.0\n"
    assert (env["units"] / "nec-ai-attendant.service").is_file()
    backup = next(env["backups"].glob("engine-*"))
    assert (backup / "attendant.py").read_text() == "old attendant.py\n" and (backup / "attendant.db").is_file()
    assert ("systemctl", "restart", "nec-ai-attendant") in env["calls"]
    assert not any(c[0].endswith("pip") for c in env["calls"])  # requirements unchanged: no pip


def test_bad_checksum_installs_nothing(env, monkeypatch):
    urls = release("0.3.0", new_files("0.3.0"), bad_sum=True)
    monkeypatch.setattr(up, "fetch", lambda url, limit=0: urls[url])
    (env["state"] / "request.json").write_text(json.dumps({"component": "engine", "version": "0.3.0"}))
    assert up.main() == 1
    status = json.loads((env["state"] / "status.json").read_text())
    assert status["state"] == "failed" and "checksum" in status["message"]
    assert (env["app"] / "attendant.py").read_text() == "old attendant.py\n"


def test_release_without_checksums_is_refused(env, monkeypatch):
    urls = release("0.2.0", new_files("0.2.0"))
    rel = json.loads(urls["https://api.github.com/repos/olliemaller/nec-ai-attendant/releases/tags/v0.2.0"])
    rel["assets"] = rel["assets"][:1]
    urls["https://api.github.com/repos/olliemaller/nec-ai-attendant/releases/tags/v0.2.0"] = json.dumps(rel).encode()
    monkeypatch.setattr(up, "fetch", lambda url, limit=0: urls[url])
    (env["state"] / "request.json").write_text(json.dumps({"component": "engine", "version": "0.2.0"}))
    assert up.main() == 1
    assert "SHA256SUMS" in json.loads((env["state"] / "status.json").read_text())["message"]


def test_unhealthy_update_is_rolled_back(env, monkeypatch):
    (env["app"] / "venv" / "bin").mkdir(parents=True)
    (env["app"] / "venv" / "bin" / "pip").write_text("")
    files = new_files("0.3.0")
    files["requirements.txt"] = "something-new\n"
    urls = release("0.3.0", files)
    monkeypatch.setattr(up, "fetch", lambda url, limit=0: urls[url])
    monkeypatch.setattr(up, "healthy", lambda name, version, wait_s=0: False)
    (env["state"] / "request.json").write_text(json.dumps({"component": "engine", "version": "0.3.0"}))
    assert up.main() == 1
    status = json.loads((env["state"] / "status.json").read_text())
    assert status["state"] == "failed" and status["rolled_back"] and "put back" in status["message"]
    assert (env["app"] / "attendant.py").read_text() == "old attendant.py\n"
    pips = [c for c in env["calls"] if str(c[0]).endswith("pip")]
    assert len(pips) == 3  # freeze, new requirements, then the old ones again (freeze was empty)


def test_unpack_refuses_odd_files(tmp_path):
    link = tarfile.TarInfo("nec-ai-attendant/evil")
    link.type = tarfile.SYMTYPE
    link.linkname = "/etc/shadow"
    trav = tarfile.TarInfo("../../etc/cron.d/x")
    trav.size = 1
    for extra in ((link,), (trav,)):
        urls = release("0.3.0", {"a": "b"}, extra=extra)
        path = tmp_path / "t.tar.gz"
        path.write_bytes(urls["https://dl/tar"])
        with pytest.raises(up.Failed):
            up.unpack(path, tmp_path / "out")


def test_only_https(monkeypatch):
    with pytest.raises(up.Failed):
        up.fetch("http://example.com/x")


def test_unpacked_release_is_readable_by_the_service_users(tmp_path):
    import io
    import os
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, mode in (("dashboard/app.py", 0o600), ("install.sh", 0o700)):
            data = b"x"
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            tar.addfile(info, io.BytesIO(data))
    (tmp_path / "r.tar.gz").write_bytes(buf.getvalue())
    old = os.umask(0o077)
    try:
        up.unpack(tmp_path / "r.tar.gz", tmp_path / "x")
    finally:
        os.umask(old)
    assert (tmp_path / "x").stat().st_mode & 0o777 == 0o755
    assert (tmp_path / "x" / "dashboard").stat().st_mode & 0o777 == 0o755
    assert (tmp_path / "x" / "dashboard" / "app.py").stat().st_mode & 0o777 == 0o644
    assert (tmp_path / "x" / "install.sh").stat().st_mode & 0o777 == 0o755


def test_older_versions_are_refused(env, monkeypatch):
    (env["app"] / "attendant_store.py").write_text('VERSION = "0.12.2"\n')
    fetched = []
    monkeypatch.setattr(up, "fetch", lambda url, limit=0: fetched.append(url))
    (env["state"] / "request.json").write_text(json.dumps({"component": "engine", "version": "0.9.10"}))
    assert up.main() == 1
    status = json.loads((env["state"] / "status.json").read_text())
    assert status["state"] == "failed" and "older" in status["message"] and fetched == []
    assert up.installed_version("engine") == (0, 12, 2)
    assert up.installed_version("dashboard") is None  # not installed here: nothing to compare with


def test_the_engine_settings_check_runs_as_the_service_user(env, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(up, "sh", lambda run, *cmd, **kw: seen.append(kw.get("user")))
    up.check_config(None, "engine", up.COMPONENTS["engine"], tmp_path)
    assert seen == ["nec-ai-attendant"]


@pytest.mark.parametrize("name", ["speech/speech_server.py", "nec-ai-attendant-speech.service"])
def test_a_changed_speech_program_needs_install_sh(env, monkeypatch, name):
    installed = env["units"] / name if name.endswith(".service") else env["app"] / name
    installed.parent.mkdir(exist_ok=True)
    installed.write_text("same\n")
    monkeypatch.setattr(up, "healthy", lambda name, version, wait_s=0: True)
    for text, code in (("changed\n", 1), ("same\n", 0)):
        urls = release("0.3.0", {**new_files("0.3.0"), name: text})
        monkeypatch.setattr(up, "fetch", lambda url, limit=0, urls=urls: urls[url])
        (env["state"] / "request.json").write_text(json.dumps({"component": "engine", "version": "0.3.0"}))
        assert up.main() == code
        if code:
            assert "install.sh" in json.loads((env["state"] / "status.json").read_text())["message"]
            assert (env["app"] / "attendant.py").read_text() == "old attendant.py\n"
            assert not list(env["backups"].iterdir())


def test_roll_back_puts_back_the_exact_packages_that_were_installed(env, monkeypatch):
    (env["app"] / "venv" / "bin").mkdir(parents=True)
    (env["app"] / "venv" / "bin" / "pip").write_text("")
    files = new_files("0.3.0")
    files["requirements.txt"] = "numpy==9.9.9 --hash=sha256:00\n"
    urls = release("0.3.0", files)
    monkeypatch.setattr(up, "fetch", lambda url, limit=0: urls[url])
    monkeypatch.setattr(up, "healthy", lambda name, version, wait_s=0: False)
    pips = []

    def sh(run, *cmd, **kw):
        if str(cmd[0]).endswith("pip"):
            pips.append(cmd)
            if cmd[1] == "freeze":
                return "numpy==2.5.5\nscipy==1.18.1"
        return ""

    monkeypatch.setattr(up, "sh", sh)
    (env["state"] / "request.json").write_text(json.dumps({"component": "engine", "version": "0.3.0"}))
    assert up.main() == 1
    assert pips[0][1] == "freeze" and pips[1][-1].endswith("x/nec-ai-attendant/requirements.txt")
    back = pips[2]
    assert "--no-deps" in back and back[-1].endswith("pip-freeze.txt")
    saved = next(env["backups"].glob("engine-*"))
    assert (saved / "pip-freeze.txt").read_text() == "numpy==2.5.5\nscipy==1.18.1\n"


def failing_update(env, monkeypatch, health):
    """An engine update to 0.3.0 from 0.2.0 whose health checks answer as given; returns the final status."""
    (env["app"] / "attendant_store.py").write_text('VERSION = "0.2.0"\n')
    urls = release("0.3.0", {**new_files("0.3.0"), "systemd/nec-ai-attendant-updater.path": "[Path]\n"})
    monkeypatch.setattr(up, "fetch", lambda url, limit=0: urls[url])
    asked = []
    monkeypatch.setattr(up, "healthy", lambda name, version, wait_s=0: asked.append(version) or health[version])
    (env["state"] / "request.json").write_text(json.dumps({"component": "engine", "version": "0.3.0"}))
    assert up.main() == 1 and asked == ["0.3.0", "0.2.0"]
    return json.loads((env["state"] / "status.json").read_text())


def test_roll_back_restores_the_service_files_and_checks_health(env, monkeypatch):
    unit = env["units"] / "nec-ai-attendant.service"
    unit.write_text("[Service]\nUser=old\n")
    status = failing_update(env, monkeypatch, {"0.3.0": False, "0.2.0": True})
    assert unit.read_text() == "[Service]\nUser=old\n"
    assert not (env["units"] / "nec-ai-attendant-updater.path").exists()  # the update added it
    last = [c for c in env["calls"] if c[0] == "systemctl"][-2:]
    assert last == [("systemctl", "daemon-reload"), ("systemctl", "restart", "nec-ai-attendant")]
    assert status["state"] == "failed" and "put back and is answering" in status["message"]


def test_a_roll_back_that_doesnt_answer_says_so(env, monkeypatch):
    status = failing_update(env, monkeypatch, {"0.3.0": False, "0.2.0": False})
    assert status["state"] == "failed" and "isn't answering" in status["message"]
