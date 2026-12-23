"""Voice ID: enrolment, voice checks, PINs and what a verified outside caller may do."""
from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

import attendant as at
import voiceid as vid


# ---- voiceid.py ----
def test_words_spell_out_digits():
    assert vid.words("Seven, 3 nine 25") == ["seven", "three", "nine", "two", "five"]


def test_enrol_sentence_similarity():
    phrase = vid.ENROL_PHRASES[0]
    assert vid.similarity(phrase, "hello this is me calling home") == 1.0
    assert vid.similarity(phrase, "hello it's me calling home") > 0.6
    assert vid.similarity(phrase, "what's the weather like") < 0.3
    assert vid.similarity(vid.ENROL_PHRASES[4], "7 3 9 2 5 8") == 1.0


def test_challenge_phrase_and_check():
    assert vid.challenge_ok("purple wombat seven four", "Purple wombat, 7 4.")
    assert vid.challenge_ok("purple wombat seven four", "um purple wombat seven four")
    assert not vid.challenge_ok("purple wombat seven four", "purple wombat seven")
    assert not vid.challenge_ok("purple wombat seven four", "wombat purple seven four")
    # Misheard object/colour words count when they are clearly nearest the word asked for; digits stay exact.
    assert vid.challenge_ok("green teapot nine three five three", "Green T-pop 9353")
    assert vid.challenge_ok("green teapot nine three five three", "Grean teapot nine three five three")
    assert not vid.challenge_ok("green teapot nine three five three", "green tractor nine three five three")
    assert not vid.challenge_ok("green teapot nine three five three", "Green T-pop 935")
    assert not vid.challenge_ok("green teapot nine three five three", "Green T-pop 9354")
    # run together by speech recognition (a real call): words glued, digits glued to the last word
    assert vid.challenge_ok("brown dolphin nine seven five six", "browndolphin9756")
    assert vid.challenge_ok("brown dolphin nine seven five six", "Brown dolphin9756.")
    assert not vid.challenge_ok("brown dolphin nine seven five six", "browndolphin9757")
    assert not vid.challenge_ok("brown dolphin nine seven five six", "bluedolphin9756")
    # "red" heard as "head" (a real call); a different colour is still refused
    assert vid.challenge_ok("red kangaroo four five zero nine", "head kangaroo 4509.")
    assert not vid.challenge_ok("red kangaroo four five zero nine", "green kangaroo 4509.")
    assert not vid.challenge_ok("red kangaroo four five zero nine", "head kangaroo 4508.")
    assert not vid._sounds_like("pink", "nine")  # a spoken digit never stands in for a colour or object


def test_challenge_phrases_are_words_only():
    # Real 8 kHz calls got the digits themselves wrong ("three one two nine" heard as "3923"), so no digits now.
    for p in (vid.challenge_phrase() for _ in range(200)):
        w = p.split()
        assert len(w) == 6 and not any(x in vid.SPOKEN_DIGITS for x in w), p
        assert all(c in vid.COLOURS for c in w[0::2]) and all(t in vid.THINGS for t in w[1::2]), p
        assert len(set(w)) == 6, p  # three different colours and three different objects
    phrases = {vid.challenge_phrase() for _ in range(50)}
    assert len(phrases) > 45  # random each time: an old recording won't fit
    assert vid.challenge_line("purple wombat silver rocket green teapot") == "purple wombat. silver rocket. green teapot"


def test_word_challenge_check():
    asked = "golden volcano silver kangaroo pink teapot"
    assert vid.challenge_ok(asked, "Golden volcano, silver kangaroo, pink teapot.")
    assert vid.challenge_ok(asked, "um, golden volcano. Silver kangaroo. Pink teapot")
    assert vid.challenge_ok(asked, "goldenvolcano silverkangaroo pink T-pop")  # run together, a misheard object
    assert not vid.challenge_ok(asked, "golden volcano silver kangaroo")  # a pair missing
    assert not vid.challenge_ok(asked, "silver kangaroo golden volcano pink teapot")  # out of order
    # a recording of a different phrase fails, even one sharing most of the words
    assert not vid.challenge_ok(asked, "golden volcano silver kangaroo pink rocket")
    assert not vid.challenge_ok(asked, "blue penguin red tractor green koala")


def test_spoken_pin_digits():
    assert vid.spoken_digits("four seven, two 9") == "4729"
    assert vid.spoken_digits("It's 1 2 3 4.") == "1234"
    assert vid.spoken_digits("oh one oh nine") == "0109"
    assert vid.spoken_digits("hello there") == ""


def test_pin_hash():
    h = vid.hash_pin("4729")
    assert h.startswith("pbkdf2_sha256$") and "4729" not in h
    assert vid.check_pin("4729", h) and not vid.check_pin("4728", h) and not vid.check_pin("", h)
    assert not vid.check_pin("4729", "garbage")
    assert vid.hash_pin("4729") != h  # salted
    for bad in ("123", "1234567", "12a4", ""):
        with pytest.raises(ValueError):
            vid.hash_pin(bad)


def test_combine_and_cosine():
    rng = np.random.default_rng(1)
    me = rng.normal(size=512)
    samples = [me + rng.normal(scale=0.3, size=512) for _ in range(6)]
    print_, consistency = vid.combine(samples)
    assert abs(np.linalg.norm(print_) - 1) < 1e-5
    assert consistency > 0.9
    assert vid.cosine(print_, me) > 0.95
    assert abs(vid.cosine(print_, rng.normal(size=512))) < 0.2


def test_resample_to_16k():
    pcm = (np.sin(np.arange(8000) / 5) * 8000).astype("<i2").tobytes()
    out = vid.pcm8k_to_float16k(pcm)
    assert out.dtype == np.float32 and abs(out.size - 16000) <= 2 and float(np.max(np.abs(out))) <= 0.25


def test_model_missing_is_reported_not_raised(tmp_path):
    v = vid.VoiceId(str(tmp_path / "nope.onnx"))
    assert v.load() is False and v.error
    with pytest.raises(RuntimeError):
        v.embed(b"\0" * 16000)


# ---- the engine ----
def make_voice_app(tmp_path, **cfg_over):
    cfg = at.load_config(None)
    cfg["directory"] = {"103": "Alex", "104": "Sam", "105": "the study"}
    cfg["db_file"] = str(tmp_path / "att.db")
    cfg["recordings_dir"] = str(tmp_path / "rec")
    cfg["messages_file"] = str(tmp_path / "messages.jsonl")
    cfg["calls_file"] = str(tmp_path / "calls.jsonl")
    cfg["after_hours"] = {"enabled": False, "start": "22:00", "end": "07:00"}
    cfg["voice_challenge_rounds"] = 1  # the older tests script one round; the 0.12 tests below set 2
    cfg.update(cfg_over)
    app = at.App(cfg, load_models=False)
    app.voice.model.load = lambda: True  # the real model isn't needed: embeddings are faked below
    return app


ME = np.zeros(512, dtype=np.float32)
ME[0] = 1.0
SOMEONE_ELSE = np.zeros(512, dtype=np.float32)
SOMEONE_ELSE[1] = 1.0


def enrol_alex(app, pin=None):
    app.store.save_voiceprint("Alex", ME.tolist(), "test.onnx", 6, 0.9)
    if pin:
        app.voice.set_pin("Alex", pin)


def test_voice_people_are_people_not_rooms(tmp_path):
    app = make_voice_app(tmp_path)
    assert app.voice.people() == {"Alex": "103", "Sam": "104"}
    with pytest.raises(ValueError):
        app.voice.arm("the study")
    with pytest.raises(ValueError):
        app.voice.arm("Mallory")


def test_voice_off_without_a_database(tmp_path):
    cfg = at.load_config(None)
    cfg["db_file"] = ""
    assert at.App(cfg, load_models=False).voice is None


def test_enrolment_is_armed_for_one_extension_and_expires(tmp_path):
    app = make_voice_app(tmp_path, voice_enrol_minutes=1)
    armed = app.voice.arm("Alex".lower())
    assert armed["person"] == "Alex" and armed["extension"] == "103" and armed["dial"] == "900"
    assert app.voice.take_enrolment("104") == ""  # someone else's phone
    assert app.voice.take_enrolment("103") == "Alex"
    assert app.voice.take_enrolment("103") == ""  # only once
    app.voice.arm("Sam")
    app.voice.armed["expires"] = time.time() - 1
    assert app.voice.take_enrolment("104") == ""
    assert app.voice.public()["state"] == "expired"
    app.voice.cancel()
    assert app.voice.public() is None


def test_pin_and_forget(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app, pin="4729")
    assert app.voice.has_pin("Alex") and app.voice.enrolled_people() == ["Alex"]
    assert "4729" not in (app.store.pin_hash("Alex") or "")
    with pytest.raises(ValueError):
        app.voice.set_pin("Alex", "12")
    app.voice.set_pin("Alex", None)
    assert not app.voice.has_pin("Alex") and app.voice.enrolled_people() == ["Alex"]
    assert app.voice.forget("Alex") and app.voice.enrolled_people() == []
    people = {p["person"]: p for p in app.voice.summary()["people"]}
    assert people["Alex"]["enrolled"] is False and people["Sam"]["pin_set"] is False


def test_lockout_after_failed_checks(tmp_path):
    app = make_voice_app(tmp_path, voice_max_fails=2)
    for _ in range(2):
        app.store.log_voice_check("c1", "Alex", "pin", None, False, "wrong PIN")
    assert app.voice.locked("Alex", "pin") and not app.voice.locked("Alex", "voice")


def tool(app, info, name, args):
    return asyncio.run(app.brain.tool(info, name, args))


def test_outside_tools_follow_verification(tmp_path):
    app = make_voice_app(tmp_path)
    info = at.CallInfo("u1", caller="0491570157", mode="outside")
    names = lambda: [t["function"]["name"] for t in app.brain.tools_for(info)]  # noqa: E731
    assert names() == ["transfer_call", "take_message", "end_call"]  # nobody enrolled yet
    enrol_alex(app)
    assert "verify_caller" in names() and "house_control" not in names()
    policy, _ = app.brain._call_details(info)
    assert "call verify_caller first" in policy
    info.voice_person = "Alex"
    assert "read_messages" in names() and "house_control" in names() and "verify_caller" not in names()
    assert "confirmed by voice that this caller is Alex" in app.brain._call_details(info)[0]
    late = at.CallInfo("u2", mode="outside", after_hours=True)
    assert "verify_caller" not in [t["function"]["name"] for t in app.brain.tools_for(late)]


def test_verify_caller_sets_a_scripted_step(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    info = at.CallInfo("u1", caller="0491570157", mode="outside")
    res, say = tool(app, info, "verify_caller", {"person": "Alex".lower()})
    assert res["ok"] and say is None and info.pending == "verify" and info.pending_args == {"person": "Alex"}
    info.pending = ""
    res, _ = tool(app, info, "verify_caller", {"person": "Sam"})  # no voice ID
    assert res["ok"] is False and not info.pending
    res, _ = tool(app, at.CallInfo("u2", caller="103", mode="internal"), "verify_caller", {"person": "Alex"})
    assert res["ok"] is False


def test_unverified_outside_caller_gets_nothing_private(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app, pin="4729")
    info = at.CallInfo("u1", caller="0491570157", mode="outside")
    assert tool(app, info, "read_messages", {})[0]["ok"] is False
    assert tool(app, info, "house_control", {"request": "turn on the lights"})[0]["ok"] is False
    assert not info.pending


def test_verified_caller_needs_a_pin_for_the_house(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    info = at.CallInfo("u1", caller="0491570157", mode="outside", voice_person="Alex")
    res, _ = tool(app, info, "house_control", {"request": "turn on the lights"})
    assert res["ok"] is False and "no PIN" in res["error"]
    app.voice.set_pin("Alex", "4729")
    res, _ = tool(app, info, "house_control", {"request": "turn on the lights"})
    assert res["ok"] and info.pending == "pin" and info.pending_args["request"] == "turn on the lights"
    info.pending = ""
    res, _ = tool(app, info, "house_control", {"request": "unlock the front door"})
    assert res["ok"] is False and not info.pending  # locks and alarms stay blocked whoever asks


def test_read_messages_only_theirs(tmp_path):
    app = make_voice_app(tmp_path, voice_two_factor=[])  # 0.10 rule: an allowlisted number needs only the voice
    enrol_alex(app)
    for for_person, msg in (("Alex", "Call the plumber back"), ("Sam", "Sam's dentist"), ("", "For anyone")):
        app.store.message(None, {"for_person": for_person, "caller_name": "Alex", "message": msg})
    info = at.CallInfo("u1", caller="0491570157", mode="outside", voice_person="Alex", allowlisted=True)
    res, _ = tool(app, info, "read_messages", {})
    assert "Call the plumber back" in res["speak"] and "For anyone" in res["speak"]
    assert "Sam's dentist" not in res["speak"] and len(res["messages"]) == 2


class Script:
    """Stands in for a call: what the caller says to each question, and what the attendant said."""

    def __init__(self, session, answers):
        self.said, self.answers = [], list(answers)

        async def say(text, barge=True, tail=True, speed=None):
            self.said.append(text)
            return False

        async def answer(timeout):
            if not self.answers:
                return None
            if self.answers[0] is None:
                self.answers.pop(0)
                return None
            return b"\1\0" * 8000 * 2

        async def transcribe(pcm):
            return self.answers.pop(0), False

        session.say, session._answer, session._transcribe = say, answer, transcribe


def session_for(app, info):
    session = at.CallSession(app, None, None)
    session.info = info
    return session


def test_an_answer_the_system_missed_isnt_a_failed_attempt(tmp_path, monkeypatch):
    # Audio came but no words were recognised: logged as "nothing heard", left out of the lockout count.
    app = make_voice_app(tmp_path, voice_max_fails=1)
    enrol_alex(app)
    monkeypatch.setattr(vid, "challenge_phrase", lambda rng=None: "purple wombat seven four")

    async def embed_me(pcm):
        return ME

    app.voice.embed = embed_me
    info = at.CallInfo("u1", caller="0491570157", mode="outside", call_id="c1")
    s = session_for(app, info)
    Script(s, ["", ""])
    asyncio.run(s.voice_check(info, "Alex"))
    assert info.voice_person == "" and {c["detail"] for c in app.store.voice_checks()} == {at.NOTHING_HEARD}
    assert not app.voice.locked("Alex", "voice")


def test_voice_check_passes_and_fails(tmp_path, monkeypatch):
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    monkeypatch.setattr(vid, "challenge_phrase", lambda rng=None: "purple wombat seven four")

    async def embed_me(pcm):
        return ME

    async def embed_other(pcm):
        return SOMEONE_ELSE

    info = at.CallInfo("u1", caller="0491570157", mode="outside", call_id="c1")
    s = session_for(app, info)
    Script(s, ["purple wombat 7 4"])
    app.voice.embed = embed_me
    note = asyncio.run(s.voice_check(info, "Alex"))
    assert info.voice_person == "Alex" and "passed" in note

    info2 = at.CallInfo("u2", caller="0491570157", mode="outside", call_id="c2")
    s2 = session_for(app, info2)
    Script(s2, ["purple wombat 7 4"])
    app.voice.embed = embed_other
    note = asyncio.run(s2.voice_check(info2, "Alex"))
    assert info2.voice_person == "" and "failed" in note and "voice_failed" in info2.flags

    info3 = at.CallInfo("u3", caller="0491570157", mode="outside", call_id="c3")
    s3 = session_for(app, info3)
    sc = Script(s3, ["purple wombat", "orange kangaroo"])  # wrong words twice: two goes, then no
    app.voice.embed = embed_me
    note = asyncio.run(s3.voice_check(info3, "Alex"))
    assert info3.voice_person == "" and len(sc.said) == 6  # two goes, each a lead plus two pairs of words
    checks = app.store.voice_checks()
    assert [c["passed"] for c in checks][:3] == [False, False, False]
    assert {c["detail"] for c in checks} >= {"ok", "voice didn't match", "wrong words"}


def test_pin_check_by_keypad_and_voice(tmp_path):
    app = make_voice_app(tmp_path, pin_spoken=True)
    enrol_alex(app, pin="4729")
    calls = []

    async def converse(info, request, home=""):
        calls.append((request, home))
        return {"ok": True, "result": "Done."}

    app.ha_converse = converse
    info = at.CallInfo("u1", caller="0491570157", mode="outside", voice_person="Alex", call_id="c1")
    s = session_for(app, info)
    Script(s, [])

    async def listen(timeout):
        s.digits.extend(list("4729#"))
        await asyncio.sleep(0)
        return None

    s.listen = listen
    note = asyncio.run(s.pin_check(info, "turn on the lights", ""))
    assert info.pin_ok and "PIN correct" in note and calls == [("turn on the lights", "")]

    info2 = at.CallInfo("u2", caller="0491570157", mode="outside", voice_person="Alex", call_id="c2")
    s2 = session_for(app, info2)
    Script(s2, ["four seven two eight"])

    async def listen_voice(timeout):
        return b"\1\0" * 8000

    s2.listen = listen_voice
    note = asyncio.run(s2.pin_check(info2, "turn on the lights", ""))
    assert not info2.pin_ok and "wrong" in note and len(calls) == 1
    pin_checks = [c for c in app.store.voice_checks() if c["kind"] == "pin"]
    assert [c["passed"] for c in pin_checks] == [False, True]
    assert all("4729" not in c["detail"] and "4728" not in c["detail"] for c in pin_checks)


def test_enrolment_call_saves_a_voiceprint(tmp_path):
    app = make_voice_app(tmp_path)
    app.voice.arm("Alex")
    info = at.CallInfo("u1", caller="103", mode="internal", call_id="c1")
    info.enrol = app.voice.take_enrolment("103")
    s = session_for(app, info)
    rng = np.random.default_rng(2)

    async def embed(pcm):
        return ME + rng.normal(scale=0.05, size=512)

    app.voice.embed = embed
    # Sentence 2 misheard once, then right; the rest right first time.
    answers = [vid.ENROL_PHRASES[0], "what's on telly", *vid.ENROL_PHRASES[1:]]
    sc = Script(s, answers)
    asyncio.run(s.enrol(info))
    assert app.voice.enrolled_people() == ["Alex"]
    assert app.voice.public()["state"] == "done" and app.voice.public()["done"] == 6
    assert any("Once more" in x for x in sc.said) and "All done, Alex" in sc.said[-1]
    assert "PIN in the dashboard" in sc.said[-1]
    assert info.action == "hangup"
    vp = app.store.voiceprint("Alex")
    assert vid.cosine(vp, ME) > 0.85


def test_enrolment_fails_cleanly_when_unclear(tmp_path):
    app = make_voice_app(tmp_path)
    app.voice.arm("Sam")
    info = at.CallInfo("u1", caller="104", mode="internal", call_id="c1")
    info.enrol = app.voice.take_enrolment("104")
    s = session_for(app, info)

    async def embed(pcm):
        return ME

    app.voice.embed = embed
    Script(s, ["no idea"] * 12)
    asyncio.run(s.enrol(info))
    assert app.voice.enrolled_people() == [] and app.voice.public()["state"] == "failed"


def test_enrolment_needs_the_armed_house_phone(tmp_path):
    async def go():
        app = make_voice_app(tmp_path)
        app.voice.arm("Alex")
        servers = await app.start("127.0.0.1", 0, 0)
        agi_port = servers[1].sockets[0].getsockname()[1]
        from test_attendant import agi

        for caller, mode in (("0491570157", "outside"), ("104", "internal"), ("103", "internal")):
            await agi(agi_port, "start", f"00000000-0000-4000-8000-00000000010{caller[-1]}", caller, "0", "", mode)
        for s in servers:
            s.close()
        return app

    app = asyncio.run(go())
    enrolling = {i.caller: i.enrol for i in app.calls.values()}
    assert enrolling == {"0491570157": "", "104": "", "103": "Alex"}


def test_enrolment_by_code_when_the_extension_is_unknown(tmp_path):
    app = make_voice_app(tmp_path)
    armed = app.voice.arm("Sam")
    code = armed["code"]
    assert len(code) == 4 and code.isdigit()
    assert app.voice.waiting()
    assert app.voice.take_enrolment("") == ""  # no extension in the caller ID
    wrong = "0000" if code != "0000" else "1111"
    assert app.voice.take_enrolment_code(wrong) == ""
    assert app.voice.take_enrolment_code(code) == "Sam" and app.voice.public()["state"] == "in_call"
    assert app.voice.take_enrolment_code(code) == ""  # used


def test_three_wrong_codes_stop_the_set_up(tmp_path):
    app = make_voice_app(tmp_path)
    code = app.voice.arm("Sam")["code"]
    wrong = "0000" if code != "0000" else "1111"
    for _ in range(3):
        assert app.voice.take_enrolment_code(wrong) == ""
    assert app.voice.public()["state"] == "failed" and app.voice.take_enrolment_code(code) == ""
    assert "tries" not in app.voice.public()


# ---- stronger voice ID (0.6.0) ----
def test_pass_mark_follows_how_consistent_the_enrolment_was():
    assert vid.pass_mark(0.5, None) == 0.5
    assert vid.pass_mark(0.5, 0.55) == 0.5    # a loose enrolment never goes below the floor
    assert vid.pass_mark(0.5, 0.72) == 0.62
    assert vid.pass_mark(0.5, 0.95) == 0.7    # and never above 0.7


def test_messages_from_an_unlisted_number_also_need_the_pin(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    info = at.CallInfo("u1", caller="0491570157", mode="outside", voice_person="Alex")
    res, _ = tool(app, info, "read_messages", {})
    assert res["ok"] is False and "no PIN" in res["error"]
    app.voice.set_pin("Alex", "4729")
    res, _ = tool(app, info, "read_messages", {})
    assert res["ok"] and info.pending == "pin" and info.pending_args == {"then": "messages"}
    info.pending, info.pin_ok = "", True
    assert "messages" in tool(app, info, "read_messages", {})[0]


def _check(app, monkeypatch, emb, answers, late=0.0):
    monkeypatch.setattr(vid, "challenge_phrase", lambda rng=None: "purple wombat seven four two nine")
    info = at.CallInfo("u9", caller="0491570157", mode="outside", call_id="c9")
    s = session_for(app, info)
    Script(s, answers)
    if late:
        inner = s._answer

        async def slow(timeout):
            await asyncio.sleep(late)
            return await inner(timeout)

        s._answer = slow

    async def embed(pcm):
        return emb

    app.voice.embed = embed
    events = []

    async def ha_event(i, stage, **extra):
        events.append((stage, extra))

    app.ha_event = ha_event

    async def go():
        note = await s.voice_check(info, "Alex")
        await asyncio.sleep(0)  # the alert is spawned
        return note

    return info, asyncio.run(go()), events


def test_a_voice_closer_to_someone_else_in_the_house_fails(tmp_path, monkeypatch):
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    app.store.save_voiceprint("Sam", SOMEONE_ELSE.tolist(), "test.onnx", 6, 0.9)
    between = np.zeros(512, dtype=np.float32)
    between[0], between[1] = 0.8, 0.79   # close to Alex, but just as close to Sam
    info, note, events = _check(app, monkeypatch, between, ["purple wombat 7 4 2 9"])
    assert info.voice_person == "" and "failed" in note
    assert app.store.voice_checks()[0]["detail"] == "sounded more like Sam"
    assert events[0] == ("voice_failed", {"person": "Alex"})
    assert events[1][0] == "security" and events[1][1]["kind"] == "voice_failed"


def test_the_pass_mark_is_per_person(tmp_path, monkeypatch):
    app = make_voice_app(tmp_path)
    enrol_alex(app)   # consistency 0.9: pass mark 0.7
    middling = np.zeros(512, dtype=np.float32)
    middling[0], middling[2] = 0.6, 0.8   # cosine 0.6 with Alex: over the 0.5 floor, under Alex's 0.7
    info, _, _ = _check(app, monkeypatch, middling, ["purple wombat 7 4 2 9"])
    assert info.voice_person == "" and app.store.voice_checks()[0]["detail"] == "voice didn't match"
    alex = next(p for p in app.voice.summary()["people"] if p["person"] == "Alex")
    assert alex["pass_mark"] == 0.7


def test_a_slow_start_fails_like_a_recording_would(tmp_path, monkeypatch):
    app = make_voice_app(tmp_path, voice_answer_within=0.2)
    enrol_alex(app)
    info, _, _ = _check(app, monkeypatch, ME, ["purple wombat 7 4 2 9"], late=2.5)  # the fake answer is 2 s long
    assert info.voice_person == "" and app.store.voice_checks()[0]["detail"].startswith("answered after")


def test_a_spoken_pin_is_ignored_unless_allowed(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app, pin="4729")
    info = at.CallInfo("u1", caller="0491570157", mode="outside", voice_person="Alex", call_id="c1")
    s = session_for(app, info)
    sc = Script(s, ["four seven two nine"])

    async def listen_voice(timeout):
        return b"\1\0" * 8000

    s.listen = listen_voice
    note = asyncio.run(s.pin_check(info, "turn on the lights", ""))
    assert not info.pin_ok and "wrong" in note and "say it" not in sc.said[0].lower()
    assert app.store.voice_checks()[0]["detail"] == "no PIN given"


def test_challenge_answer_waits_through_a_pause(tmp_path, monkeypatch):
    """Repeating the words, people pause before the digits: the answer must not end at an ordinary turn gap."""
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    monkeypatch.setattr(vid, "challenge_phrase", lambda rng=None: "pink koala eight nine")

    async def embed_me(pcm):
        return ME

    info = at.CallInfo("u9", caller="0491570157", mode="outside", call_id="c9")
    s = session_for(app, info)
    Script(s, ["pink koala 8 9"])
    seen = []
    answer = s._answer

    async def watching(timeout):
        seen.append(s.seg.end_frames * at.FRAME_MS)
        return await answer(timeout)

    s._answer = watching
    before = s.seg.end_frames
    app.voice.embed = embed_me
    assert "passed" in asyncio.run(s.voice_check(info, "Alex"))
    assert seen == [int(at.CHALLENGE_PAUSE_S * 1000)] * 2 and s.seg.end_frames == before


# ---- a second voiceprint from an outside phone (the voice set-up line) ----
MOBILE = np.zeros(512, dtype=np.float32)
MOBILE[2] = 1.0  # the same person through a mobile: far from their house-phone print


def test_extra_voiceprints_are_kept_and_forgotten(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    app.store.save_extra_voiceprint("Alex", "outside", MOBILE.tolist(), "test.onnx", 6, 0.8)
    app.store.save_extra_voiceprint("Alex", "outside", MOBILE.tolist(), "test.onnx", 6, 0.85)  # replaced
    prints = app.store.all_voiceprints("Alex")
    assert [(round(v[0]), round(v[2]), c) for v, c in prints] == [(1, 0, 0.9), (0, 1, 0.85)]  # main one first
    assert app.store.all_voiceprints("Sam") == []
    phones = {p["person"]: p["phones"] for p in app.voice.summary()["people"]}
    assert phones == {"Alex": ["house", "outside"], "Sam": []}
    assert app.voice.forget("Alex")
    assert app.store.all_voiceprints("Alex") == []
    assert app.voice.summary()["people"][0]["phones"] == []


def test_the_best_voiceprint_counts(tmp_path, monkeypatch):
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    info, _, _ = _check(app, monkeypatch, MOBILE, ["purple wombat 7 4 2 9"])
    assert info.voice_person == ""  # from a mobile, only the house-phone print: no match
    app.store.save_extra_voiceprint("Alex", "outside", MOBILE.tolist(), "test.onnx", 6, 0.9)
    info, note, _ = _check(app, monkeypatch, MOBILE, ["purple wombat 7 4 2 9"])
    assert info.voice_person == "Alex" and "passed" in note


def test_a_rivals_extra_voiceprint_counts_too(tmp_path, monkeypatch):
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    app.store.save_voiceprint("Sam", SOMEONE_ELSE.tolist(), "test.onnx", 6, 0.9)
    app.store.save_extra_voiceprint("Sam", "outside", MOBILE.tolist(), "test.onnx", 6, 0.9)
    near_sam = np.zeros(512, dtype=np.float32)
    near_sam[0], near_sam[2] = 0.75, 0.75  # over Alex's pass mark, but as close to Sam's mobile print
    info, note, _ = _check(app, monkeypatch, near_sam, ["purple wombat 7 4 2 9"])
    assert info.voice_person == "" and app.store.voice_checks()[0]["detail"] == "sounded more like Sam"


def test_the_voice_set_up_line_only_enrols(tmp_path):
    async def go(app):
        servers = await app.start("127.0.0.1", 0, 0)
        agi_port = servers[1].sockets[0].getsockname()[1]
        from test_attendant import agi

        uid = "00000000-0000-4000-8000-000000000201"
        await agi(agi_port, "start", uid, "0400000000", "0", "", "enrol")
        for s in servers:
            s.close()
        return app.calls[uid]

    app = make_voice_app(tmp_path, answering_outside=False, record_calls=True)
    info = asyncio.run(go(app))
    assert info.enrol_only and info.mode == "outside" and not info.enrol_code  # nothing armed
    assert not info.recorded
    app.voice.arm("Alex")
    info = asyncio.run(go(app))
    assert info.enrol_only and info.enrol_code and info.enrol == ""  # the code comes first


def _enrol_line_call(app, typed):
    info = at.CallInfo("u1", caller="0400000000", mode="outside", call_id="c1", enrol_only=True,
                       enrol_code=app.voice.waiting())
    s = session_for(app, info)
    sc = Script(s, [])
    say = s.say

    async def say_then_type(text, barge=True, tail=True):
        if "four digit code" in text and typed:
            asyncio.get_running_loop().call_later(0.05, s.digits.extend, list(typed))
        return await say(text, barge, tail)

    s.say = say_then_type
    asyncio.run(s.converse(info))
    return info, sc.said


def test_the_voice_set_up_line_refuses_without_a_set_up_or_the_code(tmp_path):
    app = make_voice_app(tmp_path)
    info, said = _enrol_line_call(app, "")
    assert info.action == "hangup" and said == [said[0]] and "isn't switched on" in said[0]
    code = app.voice.arm("Alex")["code"]
    wrong = "0000" if code != "0000" else "1111"
    info, said = _enrol_line_call(app, wrong)
    assert info.action == "hangup" and said[-1] == "That code didn't match. Bye for now."
    assert not any("normal call" in x for x in said) and info.enrol == ""


def test_enrolling_on_the_set_up_line_adds_an_outside_voiceprint(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app)
    rng = np.random.default_rng(3)

    async def embed(pcm):
        return MOBILE + rng.normal(scale=0.05, size=512)

    app.voice.embed = embed
    app.voice.arm("Alex")
    info = at.CallInfo("u1", caller="0400000000", mode="outside", call_id="c1", enrol_only=True)
    info.enrol = app.voice.take_enrolment_code(app.voice.armed["code"])
    s = session_for(app, info)
    Script(s, list(vid.ENROL_PHRASES))
    asyncio.run(s.enrol(info))
    assert app.store.voiceprint("Alex") == ME.tolist()  # the house-phone print is kept
    prints = app.store.all_voiceprints("Alex")
    assert len(prints) == 2 and vid.cosine(prints[1][0], MOBILE) > 0.85

    # Someone with no voiceprint yet: the set-up line makes their main one.
    app.voice.arm("Sam")
    info = at.CallInfo("u2", caller="0400000000", mode="outside", call_id="c2", enrol_only=True)
    info.enrol = app.voice.take_enrolment_code(app.voice.armed["code"])
    s = session_for(app, info)
    Script(s, list(vid.ENROL_PHRASES))
    asyncio.run(s.enrol(info))
    assert app.store.voiceprint("Sam") is not None and len(app.store.all_voiceprints("Sam")) == 1
    phones = {p["person"]: p["phones"] for p in app.voice.summary()["people"]}
    assert phones == {"Alex": ["house", "outside"], "Sam": ["outside"]}  # Sam's main print isn't from a house phone
    app.store.save_extra_voiceprint("Sam", "outside", MOBILE.tolist(), "test.onnx", 6, 0.9)
    assert app.voice.summary()["people"][1]["phones"] == ["outside"]  # no duplicates
    app.store.save_voiceprint("Sam", SOMEONE_ELSE.tolist(), "test.onnx", 6, 0.9)  # re-enrolled from a house phone
    assert app.voice.summary()["people"][1]["phones"] == ["house", "outside"]


def test_voiceprints_from_before_0_11_1_read_as_house(tmp_path):
    import sqlite3

    import attendant_store as st

    path = str(tmp_path / "old.db")
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE voiceprints (person TEXT PRIMARY KEY, embedding TEXT, model TEXT NOT NULL DEFAULT '', "
               "samples INTEGER NOT NULL DEFAULT 0, consistency REAL, enrolled_at TEXT, pin_hash TEXT, "
               "pin_set_at TEXT)")
    db.execute("INSERT INTO voiceprints (person, embedding) VALUES ('Alex', '[1.0]')")
    db.commit()
    db.close()
    store = st.Store(path, str(tmp_path / "rec"))
    assert store.voice_people()["Alex"]["phones"] == ["house"]
    st.Store(path, str(tmp_path / "rec"))  # opening it again doesn't add the column twice


# ---- 0.11: voice AND PIN for house control and messages; security events ----
def published(app):
    seen = []
    app.store.publish = lambda kind, data: seen.append((kind, data))
    return seen


def test_voice_then_pin_is_two_factor(tmp_path, monkeypatch):
    app = make_voice_app(tmp_path)
    enrol_alex(app, pin="4729")
    monkeypatch.setattr(vid, "challenge_phrase", lambda rng=None: "purple wombat seven four")

    async def embed_me(pcm):
        return ME

    app.voice.embed = embed_me
    info = at.CallInfo("u1", caller="0400000000", mode="outside", call_id="c1", allowlisted=True)
    s = session_for(app, info)
    Script(s, ["purple wombat 7 4"])
    asyncio.run(s.voice_check(info, "Alex"))
    assert info.verified_by == "voice"
    # Allowlisted, but messages are in voice_two_factor: the PIN is still asked for.
    res, _ = tool(app, info, "read_messages", {})
    assert res["ok"] and info.pending == "pin" and info.pending_args == {"then": "messages"}

    async def typed(timeout):
        s.digits.extend(list("4729#"))
        return None

    s.listen = typed
    note = asyncio.run(s.pin_check(info, "", "", "messages"))
    assert "PIN correct" in note and info.pin_ok and info.verified_by == "voice+pin"


def test_pin_only_is_refused_house_and_messages(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app, pin="4729")
    app.store.save_voiceprint("Sam", SOMEONE_ELSE.tolist(), "test.onnx", 6, 0.9)
    info = at.CallInfo("u1", caller="0400000000", mode="outside", voice_person="Alex", pin_ok=True,
                       verified_by="pin")  # not allowlisted: see the next test
    for name, args in (("house_control", {"request": "turn on the lights"}), ("read_messages", {})):
        res, _ = tool(app, info, name, args)
        assert res["ok"] is False and "voice match as well as your PIN" in res["error"] and not info.pending
    # The voice check can be tried again, and only for the person the PIN confirmed.
    res, _ = tool(app, info, "verify_caller", {"person": "Sam"})
    assert res["ok"] and info.pending == "verify" and info.pending_args == {"person": "Alex"}


def test_an_allowlisted_number_and_the_pin_still_need_a_voice_match(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app, pin="4729")
    info = at.CallInfo("u1", caller="0491570156", mode="outside", voice_person="Alex", pin_ok=True,
                       verified_by="pin", allowlisted=True)
    for name, args in (("house_control", {"request": "turn on the lights"}), ("read_messages", {})):
        res, _ = tool(app, info, name, args)
        assert res["ok"] is False and "voice match as well as your PIN" in res["error"]

def test_pin_only_is_refused_who_is_home_but_not_other_look_ups(tmp_path):
    app = make_voice_app(tmp_path)
    enrol_alex(app, pin="4729")
    asked = []

    async def look_up(info, topic, day=""):
        asked.append(topic)
        return {"ok": True, "result": "Sunny."}

    app.look_up = look_up
    info = at.CallInfo("u1", caller="0400000000", mode="outside", voice_person="Alex", pin_ok=True,
                       verified_by="pin")
    res, _ = tool(app, info, "look_up", {"topic": "who_is_home"})
    assert res["ok"] is False and "voice match as well as your PIN" in res["error"] and not asked
    assert tool(app, info, "look_up", {"topic": "weather"})[0]["ok"] and asked == ["weather"]
    for ok in (at.CallInfo("u2", caller="0400000000", mode="outside", voice_person="Alex", verified_by="voice"),
               at.CallInfo("u3", caller="103", mode="internal")):
        assert tool(app, ok, "look_up", {"topic": "who_is_home"})[0]["ok"]
    app.cfg["voice_two_factor"] = ["house", "messages"]  # left out: a PIN alone is enough again
    assert tool(app, info, "look_up", {"topic": "who_is_home"})[0]["ok"]
    assert asked == ["weather", "who_is_home", "who_is_home", "who_is_home"]


def test_an_empty_two_factor_list_keeps_the_old_rules(tmp_path):
    app = make_voice_app(tmp_path, voice_two_factor=[])
    enrol_alex(app, pin="4729")
    sent = []

    async def converse(info, request, home=""):
        sent.append(request)
        return {"ok": True, "result": "Done."}

    app.ha_converse = converse
    info = at.CallInfo("u1", caller="0400000000", mode="outside", voice_person="Alex", pin_ok=True,
                       verified_by="pin", allowlisted=True)
    assert tool(app, info, "house_control", {"request": "turn on the lights"})[0]["ok"] and sent
    assert "messages" in tool(app, info, "read_messages", {})[0]
    voice_only = at.CallInfo("u2", caller="0400000000", mode="outside", voice_person="Alex",
                             verified_by="voice", allowlisted=True)
    assert "messages" in tool(app, voice_only, "read_messages", {})[0]  # allowlisted: the voice is enough


def test_a_wrong_pin_and_a_lockout_are_published(tmp_path):
    app = make_voice_app(tmp_path, voice_max_fails=2)
    enrol_alex(app, pin="4729")
    seen = published(app)
    info = at.CallInfo("u1", caller="0400000000", mode="outside", voice_person="Alex", call_id="c1")
    s = session_for(app, info)
    Script(s, [])

    async def typed(timeout):
        s.digits.extend(list("1111#"))
        return None

    s.listen = typed
    asyncio.run(s.pin_check(info, "turn on the lights", ""))
    asyncio.run(s.pin_check(info, "turn on the lights", ""))
    alerts = [d for k, d in seen if k == "security"]
    assert [a["kind"] for a in alerts] == ["pin_failed", "pin_failed", "lockout"]
    assert alerts[0]["caller"] == "***000" and alerts[0]["action"] == "house" and alerts[0]["call_id"] == "c1"
    assert alerts[2]["action"] == "pin" and alerts[0]["person"] == "Alex" and alerts[0]["time"]
    assert all("1111" not in str(a) and "0400000000" not in str(a) for a in alerts)


def test_phone_house_control_is_published(tmp_path):
    app = make_voice_app(tmp_path)
    seen = published(app)
    app.ha_token = "x"

    async def post(path, payload, home=""):
        return {"response": {"response_type": "action_done", "speech": {"plain": {"speech": "Done."}}}}

    app._ha_post = post
    outside = at.CallInfo("u1", caller="0400000000", mode="outside", voice_person="Alex", call_id="c1")
    asyncio.run(app.ha_converse(outside, "turn on the lights"))
    asyncio.run(app.ha_converse(at.CallInfo("u2", caller="103", mode="internal"), "turn off the lights"))
    alerts = [d for k, d in seen if k == "security"]
    assert len(alerts) == 1 and alerts[0]["kind"] == "house_control" and alerts[0]["caller"] == "***000"
    assert alerts[0]["action"] == "turn on the lights" and alerts[0]["person"] == "Alex"
    assert set(alerts[0]) == {"kind", "person", "call_id", "caller", "action", "time"}


def test_a_daily_cap_on_failed_checks_until_unlocked(tmp_path):
    app = make_voice_app(tmp_path, voice_max_fails=3, voice_daily_max_fails=6)
    for hours_ago in (20, 15, 10, 6, 3):  # under the hourly limit every hour
        app.store.log_voice_check("c1", "Alex", "pin", None, False, "wrong PIN")
        app.store.db.execute("UPDATE voice_checks SET epoch = ? WHERE id = (SELECT MAX(id) FROM voice_checks)",
                             (time.time() - hours_ago * 3600,))
    assert not app.voice.locked("Alex", "pin")
    app.store.log_voice_check("c2", "Alex", "pin", None, False, "wrong PIN")
    assert app.voice.locked("Alex", "pin")  # six today: only the dashboard's unlock (or tomorrow) lets them in
    app.store.unlock("Alex")
    assert not app.voice.locked("Alex", "pin")


def test_the_lockout_window_counts_by_the_clock_not_local_time_text(tmp_path):
    app = make_voice_app(tmp_path, voice_max_fails=2)
    for _ in range(2):
        app.store.log_voice_check("c1", "Alex", "pin", None, False, "wrong PIN")
    # A daylight-saving change can make a recent local time sort before the cut-off as text.
    app.store.db.execute("UPDATE voice_checks SET time = '2000-01-01T00:00:00+11:00'")
    assert app.voice.locked("Alex", "pin")


def test_a_lockout_reached_while_typing_the_pin_stops_the_check(tmp_path):
    app = make_voice_app(tmp_path, voice_max_fails=2)
    enrol_alex(app, pin="4729")
    info = at.CallInfo("u1", caller="0491570157", mode="outside", voice_person="Alex", call_id="c1")
    s = session_for(app, info)
    Script(s, [])

    async def listen(timeout):
        for _ in range(2):  # other calls use up Alex's PIN tries meanwhile
            app.store.log_voice_check("c9", "Alex", "pin", None, False, "wrong PIN")
        s.digits.extend(list("4729#"))
        await asyncio.sleep(0)
        return None

    s.listen = listen
    note = asyncio.run(s.pin_check(info, "turn on the lights", ""))
    assert not info.pin_ok and "too many" in note
