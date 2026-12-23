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
