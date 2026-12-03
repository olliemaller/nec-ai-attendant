"""Voice ID for the attendant: who is speaking, from a voiceprint made by reading set sentences.

Everything runs offline on the CPU. A speaker-embedding model (CAM++ trained on VoxCeleb, run through
sherpa-onnx) turns a stretch of speech into 512 numbers; two stretches from the same person point the same way,
so their cosine similarity is high. A voiceprint is the average of the enrolment sentences. Only those numbers
are kept, never the recordings.

Voice is never proof on its own: a recording or a cloned voice can sound like someone. So every check asks for
a random challenge phrase that was never recorded anywhere (the words must match as well as the voice), and
house control on an outside call also needs the person's spoken PIN.
"""
from __future__ import annotations

import difflib
import hashlib
import hmac
import os
import re
import secrets
from typing import Any

import numpy as np

# Read at enrolment, Siri style: varied sounds, everyday words, about two to three seconds each.
ENROL_PHRASES = [
    "Hello, this is me calling home.",
    "Could you check whether the lights are still on?",
    "Please read me any messages that came in today.",
    "Sunny mornings make for happy evenings.",
    "Seven, three, nine, two, five, eight.",
    "I'd like the house warm before I get back.",
]
MIN_GOOD = 5  # of the six sentences, at least this many must be clear before a voiceprint is saved

COLOURS = ["red", "blue", "green", "yellow", "purple", "orange", "silver", "golden", "pink", "brown"]
THINGS = ["kangaroo", "penguin", "rocket", "teapot", "dolphin", "volcano", "pelican", "lighthouse", "koala",
          "umbrella", "tractor", "wombat"]
DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
SPOKEN_DIGITS = {**{w: str(i) for i, w in enumerate(DIGIT_WORDS)}, "oh": "0", "o": "0", "nought": "0"}
PIN_RE = re.compile(r"\d{4,6}")
PBKDF2_ROUNDS = 200_000


def words(text: str) -> list[str]:
    """Lower-case words, with digits spelt out (speech recognition writes "7" or "seven")."""
    out = []
    for w in re.findall(r"[a-z0-9']+", text.lower()):
        if w.isdigit():
            out.extend(DIGIT_WORDS[int(d)] for d in w)
        else:
            out.append(w)
    return out


def similarity(expected: str, heard: str) -> float:
    """0..1: how closely the words heard follow the sentence asked for."""
    return difflib.SequenceMatcher(None, words(expected), words(heard)).ratio()


def challenge_phrase(rng: secrets.SystemRandom | None = None) -> str:
    """A random, never-recorded phrase such as "purple wombat seven four two nine": about four seconds of speech,
    enough for a steady voiceprint (two seconds wasn't), and 120,000 combinations."""
    rng = rng or secrets.SystemRandom()
    return " ".join([rng.choice(COLOURS), rng.choice(THINGS), *(rng.choice(DIGIT_WORDS) for _ in range(4))])


def pass_mark(floor: float, consistency: float | None) -> float:
    """The score a person's voice check must reach. Someone whose six enrolment sentences matched each other
    closely gets a higher bar than the floor (a stranger has less room to scrape through); never above 0.7, so a
    cold or a bad line doesn't lock them out."""
    if consistency is None:
        return floor
    return round(max(floor, min(float(consistency) - 0.1, 0.7)), 3)


def challenge_ok(expected: str, heard: str) -> bool:
    """Every challenge word must be there, in order (other words such as "um" are allowed)."""
    want, got = words(expected), words(heard)
    i = 0
    for w in got:
        if i < len(want) and w == want[i]:
            i += 1
    return i == len(want)


def spoken_digits(text: str) -> str:
    """The digits in a spoken PIN: "four seven, two 9" -> "4729"."""
    out = []
    for w in re.findall(r"[a-z]+|\d", text.lower()):
        if w.isdigit():
            out.append(w)
        elif w in SPOKEN_DIGITS:
            out.append(SPOKEN_DIGITS[w])
    return "".join(out)


def hash_pin(pin: str, salt: bytes | None = None) -> str:
    if not PIN_RE.fullmatch(pin):
        raise ValueError("a PIN is 4 to 6 digits")
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", pin.encode(), salt, PBKDF2_ROUNDS)
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt.hex()}${digest.hex()}"


def check_pin(pin: str, stored: str) -> bool:
    try:
        algo, rounds, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        got = hashlib.pbkdf2_hmac("sha256", pin.encode(), bytes.fromhex(salt), int(rounds))
        return hmac.compare_digest(got.hex(), digest)
    except (ValueError, TypeError):
        return False


def unit(v: Any) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(a))
    return a / n if n > 0 else a


def cosine(a: Any, b: Any) -> float:
    return float(np.dot(unit(a), unit(b)))


def combine(embeddings: list[Any]) -> tuple[np.ndarray, float]:
    """(voiceprint, consistency): the normalised mean, and the lowest similarity of any sample to it."""
    vecs = [unit(e) for e in embeddings]
    mean = unit(np.mean(vecs, axis=0))
    return mean, min(cosine(v, mean) for v in vecs)


def pcm8k_to_float16k(pcm: bytes) -> np.ndarray:
    """8 kHz 16-bit phone audio -> 16 kHz float, which is what the embedding model was trained on."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if x.size < 2:
        return x
    t_old = np.arange(x.size)
    t_new = np.arange(0, x.size - 1, 0.5)
    return np.interp(t_new, t_old, x).astype(np.float32)


class VoiceId:
    """The speaker-embedding model. load() is cheap to call again; embed() is CPU-bound (~35 ms for 3 s)."""

    def __init__(self, model: str, threads: int = 2) -> None:
        self.model = model
        self.threads = threads
        self.extractor: Any = None
        self.error = ""

    def load(self) -> bool:
        if self.extractor is not None:
            return True
        try:
            import sherpa_onnx

            if not os.path.isfile(self.model):
                raise FileNotFoundError(self.model)
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=self.model, num_threads=self.threads)
            self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        except Exception as exc:  # noqa: BLE001 - voice ID off, calls carry on
            self.error = str(exc) or exc.__class__.__name__
            return False
        return True

    @property
    def name(self) -> str:
        return os.path.basename(self.model)

    def embed(self, pcm: bytes) -> np.ndarray:
        if not self.load():
            raise RuntimeError(f"voice ID model not loaded: {self.error}")
        stream = self.extractor.create_stream()
        stream.accept_waveform(16000, pcm8k_to_float16k(pcm))
        stream.input_finished()
        return unit(self.extractor.compute(stream))
