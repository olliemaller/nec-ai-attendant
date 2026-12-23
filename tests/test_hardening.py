"""The December security review: each test here failed before its fix."""
from __future__ import annotations

import asyncio

import pytest

import attendant as at
import voiceid as vid
from test_skills import FakeTap, PairStt, asks, meta, run, skills_for, voice_ready
from test_voice import ME, SOMEONE_ELSE, Script, enrol_alex, make_voice_app, session_for


# ---- the voice check's words ---------------------------------------------------------------------------------
def test_a_recital_of_the_whole_word_list_passes_no_challenge():
    every = " ".join(vid.COLOURS + vid.THINGS)
    pairs = " ".join(f"{c} {t}" for c in vid.COLOURS for t in vid.THINGS)
    for recital in (every, pairs, every.replace(" ", "")):
        for _ in range(20):
            phrase = vid.challenge_phrase()
            assert not vid.challenge_ok(phrase, recital)
            assert not vid.challenge_ok(" ".join(phrase.split()[:2]), recital)
    assert not vid.challenge_ok("golden teapot", "golden teapot pink koala")  # also after the right words
    assert not vid.challenge_ok("golden teapot", "pinkkoala golden teapot")  # and run together


def test_a_few_other_words_or_a_repeat_still_pass():
    for heard in ("um golden teapot", "Golden teapot. Golden teapot.", "ok, it was golden teapot", "golden, um, golden teapot",
                  "golden T-pop, golden T-pop"):
        assert vid.challenge_ok("golden teapot", heard), heard
    assert not vid.challenge_ok("golden teapot", "well I was thinking about it and then golden something teapot")
    # a pair asked earlier in the same go may be said again
    assert vid.challenge_ok("pink koala", "golden teapot, pink koala", "golden teapot")
    assert not vid.challenge_ok("pink koala", "golden teapot, blue koala, pink koala", "golden teapot")


# ---- who is confirmed, and what is learnt ---------------------------------------------------------------------
def checked(tmp_path, monkeypatch, uid, answers, texts, embeddings, allow=True, **cfg):
    """An AVA call judged for real: (skills, call(tool name, args)). Alex and Sam are enrolled, PINs 2468 and 1357."""
    skills, _ = skills_for(tmp_path, monkeypatch, **cfg)
    app = skills.app
    app.voice.model.load = lambda: True
    enrol_alex(app, pin="2468")
    app.store.save_voiceprint("Sam", SOMEONE_ELSE.tolist(), "test.onnx", 6, 0.9)
    app.voice.set_pin("Sam", "1357")
    if allow:
        app.store.set_numbers("allow", ["0400000000"])
    monkeypatch.setattr(vid, "challenge_phrase", lambda rng=None: "golden tractor")
    monkeypatch.setattr(app, "stt", PairStt(*texts))
    embeddings = list(embeddings)

    async def embed(pcm):
        return embeddings.pop(0)

    app.voice.embed = embed
    skills.tap = FakeTap(*answers)
    skills.route("0400000000", uid)
    return skills, lambda name, args=None: run(skills.call_tool(name, args or {}, meta(uid, caller="0400000000")))


SPOKEN = (b"\1\0" * 800, 0.9)


def learnt(skills):
    return skills.app.store.get_state("voice_call_samples:Alex") or []


def test_a_voice_is_learnt_only_once_every_round_has_passed(tmp_path, monkeypatch):
    skills, call = checked(tmp_path, monkeypatch, "40.1", ["2468", SPOKEN, SPOKEN], ["golden tractor"] * 2,
                           [ME, SOMEONE_ELSE], voice_challenge_rounds=2)
    call("verify_caller", {"person": "Alex"})
    call("pin_result")
    assert "one more" in call("voice_result")["status"] and learnt(skills) == []
    call("voice_result")  # the second round is someone else's voice
    assert learnt(skills) == []


def test_a_voice_is_learnt_after_voice_and_pin(tmp_path, monkeypatch):
    skills, call = checked(tmp_path, monkeypatch, "40.2", [SPOKEN, "2468"], ["golden tractor"], [ME], allow=False)
    call("verify_caller", {"person": "Alex"})
    assert call("voice_result")["ok"] and learnt(skills) == []  # their PIN hasn't been asked for yet
    call("read_messages")
    assert call("pin_result")["ok"] and len(learnt(skills)) == 1


def test_a_voice_is_learnt_only_after_the_phone_approves(tmp_path, monkeypatch):
    skills, call = checked(tmp_path, monkeypatch, "40.3", ["2468", SPOKEN], ["golden tractor"], [ME],
                           approval_notify={"Alex": "mobile_app_alexs_phone"})
    call("verify_caller", {"person": "Alex"})
    call("pin_result")
    assert call("voice_result")["ok"] and learnt(skills) == []

    async def answered(outcome):
        at.approval_done(skills.app, skills.calls["40.3"], "house", outcome)
        return len(learnt(skills))

    assert run(answered("timeout")) == 0 and run(answered("approved")) == 1


def test_one_persons_pin_doesnt_count_for_another(tmp_path, monkeypatch):
    skills, call = checked(tmp_path, monkeypatch, "41.1", ["2468", None, SPOKEN], ["golden tractor"], [SOMEONE_ELSE])
    call("verify_caller", {"person": "Alex"})
    assert call("pin_result")["ok"]
    info = skills.calls["41.1"]
    run(skills.tap.stop(skills.checks.pop("41.1")["listening"]))
    asked = call("verify_caller", {"person": "Sam"})  # Alex's PIN was right, Sam's hasn't been given
    assert asked["speak"].startswith("Please type your PIN") and not info.pin_ok


def test_a_handover_keeps_the_pin_with_its_person(tmp_path, monkeypatch):
    skills, call = checked(tmp_path, monkeypatch, "41.2", [], [], [])
    at.pin_given(skills.calls["41.2"], "Alex")
    at.voice_passed(skills.calls["41.2"], "Sam")
    info = skills.calls["41.2"]
    assert not info.pin_ok and info.verified_by == "voice"
    skills.route("0400000000", "41.3", "concierge", "41.2")
    assert skills.calls["41.3"].voice_person == "Sam" and not skills.calls["41.3"].pin_ok
    at.voice_passed(info, "Alex")
    at.pin_given(info, "Alex")
    skills.route("0400000000", "41.4", "concierge", "41.2")
    new = skills.calls["41.4"]
    assert new.pin_ok and new.pin_person == "Alex" and new.verified_by == "voice+pin"
