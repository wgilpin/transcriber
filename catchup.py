#!/usr/bin/env python3
"""What did I miss: a summary of the last few minutes of a meeting in progress.

The recording is already on disk and still growing, so this reads the tail of
far.wav and mic.wav rather than cutting the capture into segments. Both files
end at the present moment whatever time each one started, so the last N seconds
of each cover the same window and nothing has to line up two clocks.

This runs inside a worker that lives only as long as the meeting, because the
ASR model is too large to sit in memory between calls.
"""

import logging
import os
import struct
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import ollama
import soundfile as sf
from scipy.signal import resample_poly

import transcribe as T

WINDOW_S = 300.0          # how far back to look
MODEL = "ifm/k2-horizon:3.7b"
NUM_CTX = 4096            # the window is ~1100 tokens; 32k would cost GB for nothing
KEEP_ALIVE = "30m"        # hold the model for the length of the meeting
POLL_S = 0.25
ASR_RATE = 16000          # what Parakeet wants; sending 48k makes it resample anyway
SILENT_PEAK = 0.01        # -40 dBFS. Below this a track holds no speech to find
ORPHAN_GRACE_S = 45.0     # how long to wait for capture.pid before giving up

REQUEST = "catchup.request"
HEARTBEAT = "worker.alive"

# Asking for the current topic rather than a summary is the whole point: the
# window is a slice, not a meeting, and a model told to "summarise" will
# faithfully summarise the half-sentence it starts on.
PROMPT = """The text below is the last {minutes} minutes of a meeting that is
still in progress. It begins mid-conversation, so the first line is most likely
the tail of a sentence, and it may belong to a topic the meeting has already
moved on from.

Say what they are talking about and what is being said about it, in at most 80
words. Judge the topic by where the conversation arrives, not by where this
excerpt starts. Give the substance: the position someone argues, the problem
they are circling, the number or name that matters.

Where someone decides something, asks for something or commits to something,
include it. Do not dress up an opinion or an earlier agreement as a decision
made here, and never write that there were none.

Write plain sentences. No preamble, no bullets, no heading, no closing remark.

{transcript}"""


# --- reading a file that is still being written -----------------------------
def wav_layout(path: Path) -> dict:
    """Sample rate, channel count and sample type, read from the header.

    The length recorded in the header is stale while capture is still writing,
    so it is never read here. The frame count comes from the size of the file.
    """
    with path.open("rb") as f:
        riff = f.read(12)
        if riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"{path.name} is not a WAV file")
        fmt = None
        while True:
            head = f.read(8)
            if len(head) < 8:
                raise ValueError(f"{path.name} has no data chunk")
            cid, size = struct.unpack("<4sI", head)
            if cid == b"fmt ":
                body = f.read(size)
                tag, channels, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
                # WAVE_FORMAT_EXTENSIBLE hides the real tag in the subformat GUID.
                if tag == 0xFFFE and len(body) >= 26:
                    tag = struct.unpack("<H", body[24:26])[0]
                fmt = {"tag": tag, "channels": channels, "rate": rate, "bits": bits}
            elif cid == b"data":
                if fmt is None:
                    raise ValueError(f"{path.name} puts data before fmt")
                fmt["offset"] = f.tell()
                return fmt
            else:
                f.seek(size + (size & 1), 1)   # chunks are padded to an even size


SAMPLE_TYPES = {(3, 32): ("<f4", 1.0), (1, 16): ("<i2", 32768.0), (1, 32): ("<i4", 2147483648.0)}


def read_tail(path: Path, seconds: float):
    """The last `seconds` of a growing file, as mono float32, with its rate."""
    layout = wav_layout(path)
    spec = SAMPLE_TYPES.get((layout["tag"], layout["bits"]))
    if spec is None:
        raise ValueError(f"{path.name}: format {layout['tag']} at {layout['bits']} bits")
    dtype, scale = spec

    channels, rate = layout["channels"], layout["rate"]
    frame = channels * layout["bits"] // 8
    total = max((path.stat().st_size - layout["offset"]) // frame, 0)
    want = min(total, int(seconds * rate))
    if want <= 0:
        return np.zeros(0, dtype=np.float32), rate

    with path.open("rb") as f:
        f.seek(layout["offset"] + (total - want) * frame)
        raw = f.read(want * frame)

    usable = (len(raw) // frame) * frame
    data = np.frombuffer(raw[:usable], dtype=dtype).reshape(-1, channels)
    return data.astype(np.float32).mean(axis=1) / scale, rate


def tail_words(asr, path: Path, seconds: float, scratch: Path):
    """Transcribe the tail of one track. Returns the words and how long it was.

    A silent track is skipped rather than transcribed, which matters because
    the mic is usually silent at the moment you ask what you missed, and
    recognising nothing still costs two seconds.
    """
    if not path.exists():
        return [], 0.0
    audio, rate = read_tail(path, seconds)
    length = audio.size / rate
    if audio.size < rate:                      # under a second holds no speech
        return [], length
    if float(np.abs(audio).max()) < SILENT_PEAK:
        logging.info("%s is silent over this window; skipping it", path.name)
        return [], length

    if rate != ASR_RATE:
        audio = resample_poly(audio, ASR_RATE, rate).astype(np.float32)
    clip = scratch / f"{path.stem}-tail.wav"
    sf.write(clip, audio, ASR_RATE)
    return T.transcribe_words(asr, clip), length


# --- turning two tracks into something a model can read ---------------------
def merge(tracks, covered: float) -> str:
    """One transcript from both tails.

    Each tail ends now, so a track shorter than the window started later and is
    shifted forward by the difference. No diarization: the mic track is you by
    definition and the far track is everyone else.
    """
    timed = []
    for words, length, who in tracks:
        shift = covered - length
        timed += [(w["start"] + shift, who, w["text"]) for w in words]
    timed.sort(key=lambda t: t[0])

    lines, speaker, buf = [], None, []
    for _, who, text in timed:
        if who != speaker:
            if buf:
                lines.append(f"{speaker}: {''.join(buf).strip()}")
            speaker, buf = who, []
        buf.append(text)
    if buf:
        lines.append(f"{speaker}: {''.join(buf).strip()}")
    return "\n\n".join(lines)


def ask(transcript: str, minutes: int, model: str = MODEL) -> str:
    reply = ollama.generate(
        model=model,
        prompt=PROMPT.format(minutes=minutes, transcript=transcript),
        think=False,          # both micro models spend the whole budget thinking
        keep_alive=KEEP_ALIVE,
        options={"temperature": 0.2, "num_ctx": NUM_CTX, "num_predict": 200},
    )
    return reply["response"].strip()


def warm(model: str = MODEL):
    """Load the LLM now, so the first press does not pay for it.

    The worker starts when the meeting starts, so this runs while people are
    still saying hello and costs the user nothing.
    """
    try:
        t = time.perf_counter()
        ollama.generate(model=model, prompt="hi", think=False, keep_alive=KEEP_ALIVE,
                        options={"num_ctx": NUM_CTX, "num_predict": 1})
        logging.info("%s warm in %.1fs", model, time.perf_counter() - t)
    except Exception as e:
        logging.warning("could not warm %s: %s", model, e)


def catch_up(session: Path, asr, me: str, window: float = WINDOW_S):
    """The whole job: tail both tracks, transcribe, ask. Returns text and seconds.

    The scratch clips go to a temporary directory rather than the session
    folder, which the watcher scans and the user opens in Finder.
    """
    with tempfile.TemporaryDirectory(prefix="catchup-") as tmp:
        scratch = Path(tmp)
        far, far_len = tail_words(asr, session / "far.wav", window, scratch)
        mic, mic_len = tail_words(asr, session / "mic.wav", window, scratch)

    covered = max(far_len, mic_len)
    if not far and not mic:
        return None, covered
    text = merge([(mic, mic_len, me), (far, far_len, "Others")], covered)
    return ask(text, max(1, round(covered / 60))), covered


# --- the worker -------------------------------------------------------------
def capture_alive(session: Path) -> bool:
    """Whether the capture this worker belongs to is still running.

    The pidfile alone does not answer it. A capture that crashed leaves the
    file behind, and a worker that trusted it would hold the model in memory
    until the whole app quits.
    """
    try:
        os.kill(int((session / "capture.pid").read_text().strip()), 0)
        return True
    except PermissionError:          # alive, just not ours to signal
        return True
    except (ValueError, OSError):
        return False


def serve(session: Path, asr, me: str, window: float = WINDOW_S):
    """Answer catch-up requests until the capture this belongs to goes away."""
    request, beat = session / REQUEST, session / HEARTBEAT
    started = time.monotonic()
    warm()
    logging.info("catch-up ready on %s", session.name)

    while True:
        beat.touch()

        # meetingd kills this worker at the end of the meeting. If that fails,
        # a dead capture ends it instead, so no model is left resident.
        if not capture_alive(session):
            if time.monotonic() - started > ORPHAN_GRACE_S:
                logging.info("capture has gone; stopping")
                beat.unlink(missing_ok=True)
                return
        else:
            started = time.monotonic()

        if not request.exists():
            time.sleep(POLL_S)
            continue

        request.unlink(missing_ok=True)
        clock = time.perf_counter()
        stamp = datetime.now()
        try:
            answer, covered = catch_up(session, asr, me, window)
            minutes = max(1, round(covered / 60))      # "last 0 min" helps nobody
            if answer is None:
                body = "Nothing has been said yet in this meeting."
            else:
                body = answer
            # Asterisks, not underscores: the panel shares the notes renderer,
            # which styles *this* and leaves _this_ showing its markers.
            note = (f"## What you missed · {stamp:%H:%M}\n\n{body}\n\n"
                    f"*last {minutes} min · answered in "
                    f"{time.perf_counter() - clock:.1f}s*\n")
        except Exception as e:                      # the panel must say something
            logging.error("catch-up failed: %s", e, exc_info=True)
            note = f"## What you missed · {stamp:%H:%M}\n\nIt failed: {e}\n"

        (session / f"catchup-{stamp:%H%M%S}.md").write_text(note)
        logging.info("answered in %.1fs", time.perf_counter() - clock)
