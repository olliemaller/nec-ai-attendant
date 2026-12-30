#!/usr/bin/env python3
"""Installs an attendant or dashboard release that was asked for from the dashboard.

Runs as root, started by nec-ai-attendant-updater.path when the engine writes request.json into STATE. The engine
and the dashboard never run as root: they can only ask. For each request this:

1. reads and checks the request (component and an x.y.z version, nothing else, never older than the one
   installed: an old release can bring back old bugs),
2. downloads that release from GitHub (fixed repositories, HTTPS only) and checks it against the release's
   SHA256SUMS,
3. backs up the code it is about to replace (and, for the engine, the config and a copy of the database),
4. installs it, checks the live config with the new code, and restarts the service,
5. checks the new version is the one answering, and if anything fails, puts the backup back and restarts.

Progress goes to STATE/status.json (read by the engine's API, shown on the dashboard) and STATE/updater.log.
Only the Python standard library is used, so a broken venv can't stop a roll-back.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

STATE = Path(os.environ.get("UPDATER_STATE", "/var/lib/nec-ai-attendant-updater"))
BACKUPS = Path(os.environ.get("UPDATER_BACKUPS", "/var/backups/nec-ai-attendant"))
ENGINE_CONF = Path(os.environ.get("ENGINE_CONF", "/etc/nec-ai-attendant.json"))
DASH_CONF = Path(os.environ.get("DASH_CONF", "/etc/attendant-dashboard/dashboard.toml"))
UNITS = Path(os.environ.get("UNITS_DIR", "/etc/systemd/system"))
MAX_DOWNLOAD = 60 * 1024 * 1024
VERSION_RE = re.compile(r"\d+\.\d+\.\d+")

COMPONENTS: dict[str, dict[str, Any]] = {
    "engine": {
        "repo": "olliemaller/nec-ai-attendant",
        "asset": "nec-ai-attendant.tar.gz",
        "top": "nec-ai-attendant",
        "dir": Path(os.environ.get("ENGINE_DIR", "/opt/nec-ai-attendant")),
        "files": ["attendant.py", "attendant_store.py", "voiceid.py", "updater.py", "requirements.txt"],
        "units": ["nec-ai-attendant.service", "systemd/nec-ai-attendant-updater.service",
                  "systemd/nec-ai-attendant-updater.path"],
        "service": "nec-ai-attendant",
        "version_file": "attendant_store.py",
    },
    "dashboard": {
        "repo": "olliemaller/nec-ai-attendant-dashboard",
        "asset": "attendant-dashboard.tar.gz",
        "top": "",
        "dir": Path(os.environ.get("DASH_DIR", "/opt/attendant-dashboard")),
        "files": ["dashboard", "requirements.txt"],
        "service": "attendant-dashboard",
        "version_file": "dashboard/__init__.py",
    },
}


class Failed(Exception):
    """A step failed; the message is shown on the dashboard."""


def state_file(name: str, mode: int = 0o644) -> Any:
    """Opens STATE/<name> for writing without following a link. STATE is group-writable by the engine's user, so
    a planted symlink there must not let this root process write (or chmod) a file elsewhere."""
    path = STATE / name
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    os.fchmod(fd, mode)  # whatever the umask
    return os.fdopen(fd, "w")


# ---- status and log --------------------------------------------------------------------------------------
class Run:
    def __init__(self, component: str, version: str) -> None:
        self.status: dict[str, Any] = {"state": "running", "component": component, "version": version,
                                       "started_at": time.time(), "steps": [], "message": ""}
        self.log = state_file("updater.log")

    def step(self, text: str) -> None:
        self.status["steps"].append(text)
        self.status["message"] = text
        self.write()
        self.say(text)

    def say(self, text: str) -> None:
        self.log.write(time.strftime("%H:%M:%S ") + text + "\n")
        self.log.flush()

    def write(self) -> None:
        with state_file("status.json.tmp") as fh:
            fh.write(json.dumps(self.status))
        (STATE / "status.json.tmp").replace(STATE / "status.json")

    def finish(self, state: str, message: str, **extra: Any) -> None:
        self.status.update(state=state, message=message, finished_at=time.time(), **extra)
        self.write()
        self.say(f"{state}: {message}")
        self.log.close()


def sh(run: Run, *cmd: str, timeout: int = 900, user: str | None = None, cwd: Path | None = None) -> str:
    if user:
        cmd = ("runuser", "-u", user, "--", *cmd)
    run.say("$ " + " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    out = (p.stdout + p.stderr).strip()
    if out:
        run.say(out[-4000:])
    if p.returncode != 0:
        raise Failed(f"{cmd[0] if not user else cmd[3]} failed: {out.splitlines()[-1] if out else p.returncode}")
    return out


# ---- request ---------------------------------------------------------------------------------------------
def take_request() -> tuple[str, str] | None:
    req = STATE / "request.json"
    if not req.is_file():
        return None
    try:
        data = json.loads(req.read_text()[:2000])
    finally:
        req.unlink(missing_ok=True)
    if not isinstance(data, dict):
        raise Failed("the request wasn't for a known component and version")
    comp, ver = str(data.get("component", "")), str(data.get("version", ""))
    if comp not in COMPONENTS or not VERSION_RE.fullmatch(ver):
        raise Failed("the request wasn't for a known component and version")
    return comp, ver


def installed_version(name: str) -> tuple[int, ...] | None:
    """The installed x.y.z, or None when it can't be read (nothing installed yet, or a broken install)."""
    comp = COMPONENTS[name]
    try:
        text = (comp["dir"] / comp["version_file"]).read_text()
    except OSError:
        return None
    m = re.search(r'^(?:VERSION|__version__) = "(\d+\.\d+\.\d+)"', text, re.M)
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


# ---- download and check ----------------------------------------------------------------------------------
def fetch(url: str, limit: int = MAX_DOWNLOAD) -> bytes:
    if not url.startswith("https://"):
        raise Failed("refusing a download that isn't HTTPS")
    req = urllib.request.Request(url, headers={"User-Agent": "nec-ai-attendant-updater",
                                               "Accept": "application/octet-stream, application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - HTTPS only, checked above
        data = resp.read(limit + 1)
    if len(data) > limit:
        raise Failed("the download is larger than expected")
    return data


def download(run: Run, comp: dict[str, Any], version: str, workdir: Path) -> Path:
    api = f"https://api.github.com/repos/{comp['repo']}/releases/tags/v{version}"
    try:
        release = json.loads(fetch(api, 2 * 1024 * 1024))
    except Exception as exc:  # noqa: BLE001
        raise Failed(f"couldn't find release {version} on GitHub ({exc})") from exc
    assets = {a.get("name"): a.get("browser_download_url", "") for a in release.get("assets") or []}
    if comp["asset"] not in assets:
        raise Failed(f"release {version} has no {comp['asset']}")
    if "SHA256SUMS" not in assets:
        raise Failed(f"release {version} has no SHA256SUMS, so it can't be checked: install it by hand")
    # shortcut: SHA256SUMS comes from the same release, so it catches corruption, not a tampered release (anyone
    # who can publish one can ship code that runs as root here). Upgrade: sign releases with a key kept off
    # GitHub (minisign or ssh-keygen -Y sign), pin its public key in this file and verify before unpacking.
    sums = fetch(assets["SHA256SUMS"], 64 * 1024).decode()
    want = next((line.split()[0] for line in sums.splitlines()
                 if line.split() and line.split()[-1].lstrip("*") == comp["asset"]), "")
    if not re.fullmatch(r"[0-9a-f]{64}", want):
        raise Failed(f"SHA256SUMS has no line for {comp['asset']}")
    data = fetch(assets[comp["asset"]])
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise Failed("the download doesn't match its checksum: nothing was installed")
    run.say(f"sha256 {got} ok")
    path = workdir / comp["asset"]
    path.write_bytes(data)
    return path


def unpack(tarball: Path, dest: Path) -> None:
    with tarfile.open(tarball) as tar:
        for m in tar.getmembers():
            if m.name.startswith("/") or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                raise Failed(f"refusing an odd file in the release: {m.name}")
        tar.extractall(dest, filter="data")
    # Readable by the service users whatever the umask (the dashboard's check runs as its own user).
    for path in [dest, *dest.rglob("*")]:
        if path.is_dir():
            path.chmod(0o755)
        elif path.is_file():
            path.chmod(0o755 if path.stat().st_mode & 0o100 else 0o644)


# ---- backup, install, roll back --------------------------------------------------------------------------
def backup(run: Run, name: str, comp: dict[str, Any]) -> Path:
    dest = BACKUPS / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    dest.mkdir(parents=True, mode=0o700)
    for f in comp["files"]:
        src = comp["dir"] / f
        if src.is_dir():
            shutil.copytree(src, dest / f, ignore=shutil.ignore_patterns("__pycache__"))
        elif src.is_file():
            shutil.copy2(src, dest / f)
    for rel in comp.get("units", []):  # the service files too, under the same names as in a release
        if (UNITS / Path(rel).name).is_file():
            (dest / rel).parent.mkdir(exist_ok=True)
            shutil.copy2(UNITS / Path(rel).name, dest / rel)
    if name == "engine" and ENGINE_CONF.is_file():
        shutil.copy2(ENGINE_CONF, dest / ENGINE_CONF.name)
        db = Path(json.loads(ENGINE_CONF.read_text()).get("db_file") or "")
        if db.is_file():
            with sqlite3.connect(db) as src, sqlite3.connect(dest / "attendant.db") as out:
                src.backup(out)
    run.say(f"backup in {dest}")
    keep = sorted(BACKUPS.glob(f"{name}-*"))[:-5]  # keep the five newest of each
    for old in keep:
        shutil.rmtree(old, ignore_errors=True)
    return dest


def put_files(src_root: Path, comp: dict[str, Any]) -> None:
    for f in comp["files"]:
        src, dst = src_root / f, comp["dir"] / f
        if not src.exists():
            continue
        if src.is_dir():
            tmp = dst.with_name(dst.name + ".new")
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(src, tmp)
            old = dst.with_name(dst.name + ".old")
            shutil.rmtree(old, ignore_errors=True)
            if dst.exists():
                dst.rename(old)
            tmp.rename(dst)
            shutil.rmtree(old, ignore_errors=True)
        else:
            tmp = dst.with_name(dst.name + ".new")
            shutil.copy2(src, tmp)
            tmp.chmod(0o644)
            tmp.replace(dst)
    subprocess.run(["chmod", "-R", "a+rX", str(comp["dir"])], check=False)


def put_units(run: Run, src_root: Path, comp: dict[str, Any]) -> None:
    """Service files that changed in the release. Local tweaks belong in drop-ins (<unit>.d/*.conf), which stay."""
    changed = False
    for rel in comp.get("units", []):
        src, dst = src_root / rel, UNITS / Path(rel).name
        if src.is_file() and (not dst.is_file() or dst.read_bytes() != src.read_bytes()):
            shutil.copy2(src, dst)
            dst.chmod(0o644)
            changed = True
            run.say(f"updated {dst}")
    if changed:
        subprocess.run(["systemctl", "daemon-reload"], check=False)


def restore_units(run: Run, saved: Path, comp: dict[str, Any]) -> None:
    """The service files as they were before the update, without any it added."""
    for rel in comp.get("units", []):
        if not (saved / rel).is_file():
            (UNITS / Path(rel).name).unlink(missing_ok=True)
    put_units(run, saved, comp)
    subprocess.run(["systemctl", "daemon-reload"], check=False)


def pip_install(run: Run, comp: dict[str, Any], requirements: Path) -> None:
    pip = comp["dir"] / "venv" / "bin" / "pip"
    if requirements.is_file() and pip.exists():
        sh(run, str(pip), "install", "-q", "-r", str(requirements), timeout=1800)


def check_config(run: Run, name: str, comp: dict[str, Any], code_root: Path) -> None:
    py = str(comp["dir"] / "venv" / "bin" / "python")
    if name == "engine":
        sh(run, py, str(code_root / "attendant.py"), "--config", str(ENGINE_CONF), "--check-config",
           user="nec-ai-attendant", cwd=code_root)
    else:
        sh(run, py, "-m", "dashboard", "--config", str(DASH_CONF), "check-config", user="attendant-dashboard",
           cwd=code_root)


def engine_api(path: str) -> dict[str, Any]:
    conf = json.loads(ENGINE_CONF.read_text())
    token = conf.get("api_token") or Path(conf.get("api_token_file", "")).read_text().strip()
    url = f"http://127.0.0.1:{int(conf.get('api_port', 8099))}{path}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=5) as resp:  # noqa: S310 - local engine
        return json.loads(resp.read())


def wait_for_quiet(run: Run, limit_s: int = 900) -> None:
    for i in range(limit_s // 5):
        try:
            if not engine_api("/api/status").get("active_calls"):
                return
        except Exception:  # noqa: BLE001 - engine down: nothing to wait for
            return
        if i == 0:
            run.step("Waiting for the call in progress to finish")
        time.sleep(5)
    raise Failed("calls kept going for 15 minutes: nothing was changed")


def healthy(name: str, version: str, wait_s: int = 180) -> bool:
    for _ in range(wait_s // 3):
        try:
            if name == "engine":
                if engine_api("/api/status").get("version") == version:
                    return True
            else:
                conf = tomllib.loads(DASH_CONF.read_text())["server"]
                host = conf.get("bind", "127.0.0.1")
                host = "127.0.0.1" if host in ("0.0.0.0", "") else host
                with urllib.request.urlopen(f"http://{host}:{conf.get('port', 8098)}/login",  # noqa: S310
                                            timeout=5) as resp:
                    if resp.status == 200 and version in resp.read().decode(errors="replace"):
                        return True
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(3)
    return False


def install(run: Run, name: str, version: str) -> None:
    comp = COMPONENTS[name]
    have = installed_version(name)
    if have is not None and tuple(int(x) for x in version.split(".")) < have:
        raise Failed(f"{version} is older than the installed {'.'.join(map(str, have))}: nothing was changed. "
                     "To go back a version, install it by hand.")
    with tempfile.TemporaryDirectory(prefix="attendant-update-") as tmp:
        work = Path(tmp)
        # The dashboard's settings check runs as its own user, so it must be able to read the unpacked release
        # (a TemporaryDirectory is root-only). Nothing secret is in there: it's the public release.
        work.chmod(0o755)
        run.step(f"Downloading {name} {version} and checking its checksum")
        tarball = download(run, comp, version, work)
        unpack(tarball, work / "x")
        src = work / "x" / comp["top"] if comp["top"] else work / "x"
        if not all((src / f).exists() for f in comp["files"] if f != "updater.py"):
            raise Failed("the release is missing files the install needs")
        if name == "engine":
            # shortcut: the speech program changes rarely, so install.sh updates it; do it here if that gets tiresome.
            for new in [src / "nec-ai-attendant-speech.service", *(src / "speech").glob("*")]:
                old = UNITS / new.name if new.suffix == ".service" else comp["dir"] / "speech" / new.name
                if new.is_file() and (not old.is_file() or old.read_bytes() != new.read_bytes()):
                    raise Failed(f"{version} also changes the speech program: install it with its install.sh. "
                                 "Nothing was changed.")
            wait_for_quiet(run)
        run.step("Backing up the current version")
        saved = backup(run, name, comp)
        pip = comp["dir"] / "venv" / "bin" / "pip"
        if pip.exists():  # the exact packages installed now, for a roll-back (the old requirements may be loose)
            (saved / "pip-freeze.txt").write_text(sh(run, str(pip), "freeze").strip() + "\n")
        old_reqs = (comp["dir"] / "requirements.txt").read_text() if (comp["dir"] / "requirements.txt").is_file() \
            else ""
        try:
            if (src / "requirements.txt").read_text() != old_reqs:
                run.step("Installing new Python packages")
                pip_install(run, comp, src / "requirements.txt")
            run.step("Checking the settings with the new version")
            check_config(run, name, comp, src)
            run.step("Installing and restarting")
            put_files(src, comp)
            put_units(run, src, comp)
            sh(run, "systemctl", "restart", comp["service"])
            run.step("Checking the new version answers")
            if not healthy(name, version):
                raise Failed(f"{name} {version} didn't come back healthy")
        except Exception as exc:
            run.step(f"Problem: {exc}. Putting the previous version back")
            put_files(saved, comp)
            if (saved / "requirements.txt").is_file() and (saved / "requirements.txt").read_text() != \
                    (src / "requirements.txt").read_text():
                try:
                    frozen = saved / "pip-freeze.txt"
                    if frozen.is_file() and frozen.read_text().strip():
                        sh(run, str(pip), "install", "-q", "--no-deps", "-r", str(frozen), timeout=1800)
                    else:
                        pip_install(run, comp, saved / "requirements.txt")
                except Failed as pip_exc:
                    run.say(f"pip during roll-back: {pip_exc}")
            restore_units(run, saved, comp)
            subprocess.run(["systemctl", "restart", comp["service"]], check=False)
            if have and healthy(name, ".".join(map(str, have))):
                raise Failed(f"{exc} The previous version was put back and is answering.") from exc
            raise Failed(f"{exc} The previous version was put back, but it isn't answering as it should: "
                         f"check the {comp['service']} service by hand.") from exc


def main() -> int:
    STATE.mkdir(parents=True, exist_ok=True)
    try:
        request = take_request()
    except (Failed, ValueError) as exc:
        Run("?", "?").finish("failed", str(exc))
        return 1
    if request is None:
        return 0
    name, version = request
    run = Run(name, version)
    try:
        install(run, name, version)
    except Failed as exc:
        run.finish("failed", str(exc), rolled_back=True)
        return 1
    except Exception as exc:  # noqa: BLE001 - always leave a final status for the dashboard
        run.finish("failed", f"unexpected error: {exc}")
        return 1
    run.finish("done", f"{name} {version} is installed and answering")
    return 0


if __name__ == "__main__":
    sys.exit(main())
