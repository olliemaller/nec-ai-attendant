"""Answering faster: the transfer fast path, early transcription, the first clause, and dashboard test calls."""
from __future__ import annotations

import asyncio

import pytest
from test_attendant import _sse_server, frames, make_app, run_call, silence, tool_call, voiced

import attendant as at

DIRECTORY = {"103": "Alex", "104": "Jordan", "108": "the study", "901": "Test phone"}


# ---- the words ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, ext", [
    ("Can I speak to Alex?", "103"),
    ("Hi, could I please talk to Jordan please", "104"),
    ("Is Alex there?", "103"),
    ("Could you put me through to alex", "103"),
    ("Can I leave a message for Alex?", ""),        # a message is the LLM's job
    ("When will Alex be home?", ""),
    ("Can I speak to Alex or Jordan?", ""),         # two people: let the LLM ask
    ("Can I speak to the study?", ""),              # rooms aren't people
    ("Alex please", ""),                            # no clear request: the LLM decides
    ("I don't need to talk to Alex", ""),
])
def test_transfer_request(text, ext):
    assert at.transfer_request(text, DIRECTORY) == ext


def test_names_given_in_passing_and_as_answers():
    assert at.name_from("Hi, it's Sam Lee, could I speak to Alex?", skip="Alex") == "Sam Lee"
    assert at.name_from("I'm calling about the car, can I speak to Alex?") == ""
    assert at.name_from("This is Alex here", skip="Alex") == ""
    assert at.name_answer("It's Sam.") == "Sam"
    assert at.name_answer("Sure, my name is Sam Lee") == "Sam Lee"
    assert at.name_answer("sam") == "Sam"
    assert at.name_answer("Why do you need my name?") == ""
    assert at.name_answer("I'd rather not say, just put me through please") == ""


@pytest.mark.parametrize("text, more", [
    ("Sure, my name is Joe, my phone number is", True),
    ("Sure, my name is", True),
    ("It's 0491 570", True),
    ("My number is 0491 570 156.", False),
    ("Can I leave a message for Alex?", False),
    ("Thanks, that's all.", False),
    ("I was wondering if, um", True),
    ("Let them know the parcel arrived and", True),
])
def test_unfinished(text, more):
    assert at.unfinished(text) is more


# ---- the transfer fast path ---------------------------------------------------------------------------------

def test_unknown_caller_asked_for_their_name_then_put_through_without_the_llm():
    async def go():
        app, seen = make_app([], ["Can I speak to Alex?", "It's Sam."])
        res = await run_call(app, (voiced(900) + silence(900)) * 2, 0, "outside", "0491570157", "0")
        return res, seen

    res, seen = asyncio.run(go())
    assert res["ATT_ACTION"] == "transfer" and res["ATT_TARGET"] == "103"
    assert seen == []  # the LLM was never asked


def test_name_in_the_same_sentence_puts_them_straight_through():
    async def go():
        app, seen = make_app([], ["Hi, it's Sam, can I speak to Alex please?"])
        res = await run_call(app, voiced(900) + silence(900), 0, "outside", "0491570157", "0")
        return res, seen, app

    res, seen, app = asyncio.run(go())
    assert res["ATT_ACTION"] == "transfer" and res["ATT_NAME"] == "Alex" and seen == []
    assert ("transfer", "103", {}) in app.events


def test_fast_path_leaves_refused_transfers_to_the_llm():
    async def go():
        app, seen = make_app([{"content": "Sorry, I can only take a message right now."}, tool_call("end_call", {})],
                             ["Can I speak to Alex?", "Okay bye"])
        app.cfg["unknown_caller_policy"] = "message_only"
        res = await run_call(app, (voiced(900) + silence(900)) * 2, 0, "outside", "0491570157", "0")
        return res, seen

    res, seen = asyncio.run(go())
    assert res["ATT_ACTION"] == "hangup" and seen  # the LLM answered


def test_a_long_answer_to_the_name_question_goes_to_the_llm():
    async def go():
        app, seen = make_app([{"content": "No worries, would you like to leave a message instead?"},
                              tool_call("end_call", {})],
                             ["Can I speak to Alex?", "Actually could I leave a message for him instead", "Bye"])
        res = await run_call(app, (voiced(900) + silence(900)) * 3, 0, "outside", "0491570157", "0")
        return res, seen

    res, seen = asyncio.run(go())
    assert seen and res["ATT_ACTION"] == "hangup"
    asked = [m for m in seen[0] if m["role"] == "assistant"]
    assert any("grab your name" in (m.get("content") or "") for m in asked)  # the LLM sees what we asked


def test_fast_path_can_be_switched_off():
    async def go():
        app, seen = make_app([tool_call("transfer_call", {"extension": "103"})], ["Can I speak to Alex?"])
        app.cfg["fast_transfer"] = False
        await run_call(app, voiced(900) + silence(900), 0)
        return seen

    assert asyncio.run(go())


# ---- early transcription and the end of a turn --------------------------------------------------------------

class CountingStt:
    device = "fake"

    def __init__(self, texts):
        self.texts, self.calls = list(texts), 0

    async def transcribe(self, pcm):
        self.calls += 1
        await asyncio.sleep(0.01)
        return self.texts.pop(0) if self.texts else ""


async def _listen(texts, pcm, **cfg):
    app, _ = make_app([], [])
    app.cfg.update(cfg)
    app.stt = CountingStt(texts)
    s = at.CallSession(app, None, None)

    async def feed():
        for f in frames(pcm):
            s.frames.put_nowait(f)
            await asyncio.sleep(at.FRAME_MS / 1000 / 4)  # four times real time

    task = asyncio.ensure_future(feed())
    utt = await s.listen(5)
    task.cancel()
    return s, app.stt, utt


def test_words_are_ready_when_the_turn_ends():
    s, stt, utt = asyncio.run(_listen(["Can I speak to Alex?"], silence(200) + voiced(900) + silence(1500),
                                      silence_end_ms=300, stt_early_ms=100))
    assert utt and s.utt_spec is not None and s.utt_spec.done()
    assert s.utt_spec.result() == ("Can I speak to Alex?", False) and stt.calls == 1


def test_an_unfinished_sentence_gets_more_time():
    # "my number is" then a 700 ms pause, then the number: one utterance, not two.
    pcm = silence(200) + voiced(900) + silence(700) + voiced(900) + silence(1800)
    s, stt, utt = asyncio.run(_listen(["Sure, my phone number is", "Sure, my phone number is 0491 570 156."], pcm,
                                      silence_end_ms=300, stt_early_ms=100, turn_extend_ms=1200))
    assert len(utt) / 2 / at.RATE > 2.4  # both halves
    assert s.utt_spec is not None and s.utt_spec.result()[0].endswith("156.")
    assert s.seg.last_silence_ms >= 300


def test_a_finished_sentence_ends_on_the_normal_pause():
    pcm = silence(200) + voiced(900) + silence(700) + voiced(900) + silence(1800)
    s, _, utt = asyncio.run(_listen(["Can I speak to Alex?", "It's Sam."], pcm,
                                    silence_end_ms=300, stt_early_ms=100, turn_extend_ms=1200))
    assert len(utt) / 2 / at.RATE < 1.8  # the first sentence only
    assert s.seg.last_silence_ms < 700


def test_early_transcription_can_be_switched_off():
    s, stt, utt = asyncio.run(_listen(["x"], silence(200) + voiced(900) + silence(1000), silence_end_ms=300,
                                      stt_early_ms=0))
    assert utt and s.utt_spec is None and stt.calls == 0


# ---- the first words of a reply -----------------------------------------------------------------------------

def test_the_first_clause_is_handed_over_before_the_sentence_ends():
    srv = _sse_server([{"content": "Sure thing, I can"}, {"content": " take that for you. Who's it"},
                       {"content": " for?"}])
    app, _ = make_app([], [])
    app.cfg["llm_url"] = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    got = []

    async def on_sentence(text):
        got.append(text)

    asyncio.run(app.brain._chat_stream([], [], on_sentence))
    srv.shutdown()
    assert got == ["Sure thing,", "I can take that for you.", "Who's it for?"]


def test_first_clause_can_be_switched_off():
    srv = _sse_server([{"content": "Sure thing, I can"}, {"content": " take that for you."}])
    app, _ = make_app([], [])
    app.cfg["llm_url"] = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    app.cfg["first_clause"] = False
    got = []

    async def on_sentence(text):
        got.append(text)

    asyncio.run(app.brain._chat_stream([], [], on_sentence))
    srv.shutdown()
    assert got == ["Sure thing, I can take that for you."]


# ---- test calls from the dashboard --------------------------------------------------------------------------

class VoicedTts:
    async def synth(self, text):
        return voiced(700) + silence(160)


def _test_app(llm, texts):
    app, seen = make_app(llm, texts)
    app.tts = VoicedTts()
    app.cfg["silence_end_ms"] = 300
    return app, seen


async def _test_call(app, lines, **kw):
    servers = await app.start("127.0.0.1", 0, 0)
    app.cfg["audiosocket_port"] = servers[0].sockets[0].getsockname()[1]
    try:
        return await app.test_call(lines, **kw)
    finally:
        for srv in servers:
            srv.close()


def test_a_test_call_measures_each_reply_and_changes_nothing(tmp_path):
    app, seen = _test_app([], ["Can I speak to Alex?", "It's Sam."])
    app.cfg["messages_file"] = str(tmp_path / "messages.jsonl")
    app.cfg["calls_file"] = str(tmp_path / "calls.jsonl")
    report = asyncio.run(_test_call(app, ["Can I speak to Alex?", "It's Sam."]))
    assert report["outcome"]["action"] == "transfer" and report["outcome"]["name"] == "Alex"
    assert [r["path"] for r in report["replies"]] == ["fast: asked name", "fast: put through"]
    assert all(r["caller_waited_ms"] is not None for r in report["replies"])
    assert report["lines"][0]["answered_after_ms"] is not None
    assert not (tmp_path / "calls.jsonl").exists() and not (tmp_path / "messages.jsonl").exists()
    assert app.testing is None and not app.calls and seen == []


def test_a_test_call_never_saves_a_message(tmp_path):
    app, _ = _test_app([tool_call("take_message", {"caller_name": "Sam", "message": "the parcel arrived"}),
                        {"content": "Thanks Sam, I'll pass that on."}, tool_call("end_call", {})],
                       ["It's Sam, the parcel arrived", "Thanks, bye"])
    app.cfg["messages_file"] = str(tmp_path / "messages.jsonl")
    report = asyncio.run(_test_call(app, ["It's Sam, the parcel arrived", "Thanks, bye"]))
    assert "test_message_not_saved" in report["flags"]
    assert not (tmp_path / "messages.jsonl").exists()


def test_test_calls_are_refused_during_a_real_call_and_check_their_input():
    app, _ = _test_app([], [])
    app.guard.active = 1
    with pytest.raises(RuntimeError):
        asyncio.run(app.test_call(["Hello"]))
    app.guard.active = 0
    for bad in ([], ["x" * 300], "hello", ["a"] * 9):
        with pytest.raises(ValueError):
            asyncio.run(app.test_call(bad))
    with pytest.raises(ValueError):
        asyncio.run(app.test_call(["Hello"], caller="internal", extension="555"))


def test_house_control_on_a_test_call_changes_nothing():
    app, _ = make_app([], [])
    del app.ha_converse  # the real one
    info = at.CallInfo("t", mode="internal", caller="103", test=True)
    result = asyncio.run(app.ha_converse(info, "turn off the lights"))
    assert result["ok"] and "test call" in result["result"]


def test_test_call_api():
    from aiohttp.test_utils import TestClient, TestServer

    from attendant_store import TEST_SCRIPTS, make_api

    class Engine:
        cfg = {"directory": {"103": "Alex", "108": "the study"}}

        def __init__(self):
            self.asked = []
            self.busy = False

        async def test_call(self, lines, caller, extension, after_hours):
            if self.busy:
                raise RuntimeError("a call is in progress")
            if not lines:
                raise ValueError("lines must be 1 to 8 caller lines")
            self.asked.append((lines, caller, extension, after_hours))
            return {"outcome": {"action": "transfer"}}

    eng = Engine()
    api = make_api(None, "t0ken", lambda: {}, lambda: {}, lambda c: None, engine=eng)
    auth = {"Authorization": "Bearer t0ken"}

    async def go():
        async with TestClient(TestServer(api)) as c:
            scripts = await (await c.get("/api/v1/test-call/scripts", headers=auth)).json()
            ok = await c.post("/api/v1/test-call", json={"script": "transfer"}, headers=auth)
            own = await c.post("/api/v1/test-call", json={"lines": ["Is {person} there?"], "person": "Alex",
                                                          "caller": "internal", "extension": "103"}, headers=auth)
            bad = await c.post("/api/v1/test-call", json={"lines": []}, headers=auth)
            eng.busy = True
            busy = await c.post("/api/v1/test-call", json={"script": "question"}, headers=auth)
            noauth = await c.post("/api/v1/test-call", json={"script": "question"})
            return scripts, ok.status, own.status, bad.status, busy.status, noauth.status

    scripts, ok, own, bad, busy, noauth = asyncio.run(go())
    assert scripts == TEST_SCRIPTS
    assert (ok, own, bad, busy, noauth) == (200, 200, 400, 409, 401)
    assert eng.asked[0] == (["Hi, could I please speak to Alex?", "It's Sam Lee."], "outside", "", False)
    assert eng.asked[1] == (["Is Alex there?"], "internal", "103", False)


def test_a_message_saved_too_early_asks_for_it_without_another_llm_round():
    app, seen = make_app([tool_call("take_message", {"caller_name": "Sam", "message": "the parcel has arrived"})], [])
    info = at.CallInfo("m", caller="0491570157", heard=["Hi, it's Sam, can I leave a message for Alex?"])
    history = [{"role": "user", "content": info.heard[0]}]
    text, done = asyncio.run(app.brain.respond(info, history))
    assert text == app.cfg["ask_message_prompt"] and not done
    assert len(seen) == 1 and not info.saved  # one LLM round, nothing saved
    assert app.cfg["ask_message_prompt"] in at.fixed_phrases(app.cfg)
