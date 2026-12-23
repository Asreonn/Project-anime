"""Real people as reference voices: one speaker per character, one recording per emotion.

The recordings come from EARS (107 people, 48 kHz, CC BY-NC 4.0: free for non-commercial use with credit).
Each speaker is a 600 MB zip; only the few members a character needs are read, over HTTP ranges.
"""
from __future__ import annotations

import io
import json
import re
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .core import PipelineError, log, run_cmd

EARS = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/{}.zip"
CREDIT = "Voices cloned from EARS (Richter et al. 2024), CC BY-NC 4.0, https://github.com/facebookresearch/ears_dataset"
# Our file name -> recording. "whisper" serves every line of intensity 1; calm lines use neutral.
TAKES = {"neutral": "emo_neutral_freeform", "angry": "emo_anger_freeform", "afraid": "emo_fear_freeform",
         "surprised": "emo_amazement_freeform", "sad": "emo_sadness_freeform", "happy": "emo_amusement_freeform",
         "tense": "emo_distress_freeform", "embarrassed": "emo_embarassment_freeform",       # sic
         "disgusted": "emo_disgust_freeform", "whisper": "rainbow_01_whisper", "pain": "emo_pain_freeform",
         "scream": "nonverbal_screaming", "crying": "nonverbal_crying", "yell": "nonverbal_yelling"}      # the last three without words
AGES = {"child": ("18-25",), "young": ("18-25", "26-35"), "adult": ("26-35", "36-45", "46-55"), "old": ("56-65", "66-75")}
ACTOR = re.compile(r"ears:p(\d{3})")


class Remote(io.RawIOBase):
    """A file on a server that supports ranges, readable like a local one."""

    def __init__(self, url: str):
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            if r.status != 206:
                raise PipelineError(f"{url} does not support partial downloads")
            self.url, self.size, self.at = r.geturl(), int(r.headers["Content-Range"].split("/")[1]), 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = (0, self.at, self.size)[whence] + offset
        return self.at

    def readinto(self, buffer) -> int:
        if self.at >= self.size or not len(buffer):
            return 0
        end = min(self.size, self.at + len(buffer)) - 1
        with urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{end}"}), timeout=60) as r:
            data = r.read()
        buffer[:len(data)] = data
        self.at += len(data)
        return len(data)


def fetch(actor: str, folder: Path) -> list[Path]:
    """Download the missing takes of an actor, with the silence around them removed."""
    m = ACTOR.fullmatch(actor)
    if not m or not 1 <= int(m[1]) <= 107:
        raise PipelineError(f"Unknown actor {actor!r}; use ears:p001 to ears:p107")
    speaker = f"p{m[1]}"
    folder.mkdir(parents=True, exist_ok=True)
    trim = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05"

    def one(item: tuple[str, str]) -> Path:
        name, member = item
        raw, tmp, out = folder / f".{name}.raw", folder / f".{name}.tmp.wav", folder / f"{name}.wav"
        with zipfile.ZipFile(io.BufferedReader(Remote(EARS.format(speaker)), 1 << 18)) as z, \
                z.open(f"{speaker}/{member}.wav") as src, raw.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", raw, "-af", f"{trim},areverse,{trim},areverse",
                 "-ac", 1, "-c:a", "pcm_s16le", tmp])
        raw.unlink()
        tmp.replace(out)
        return out

    missing = {k: v for k, v in TAKES.items() if not (folder / f"{k}.wav").exists()}
    if not missing:
        return []
    log(f"voices: fetching {len(missing)} recordings of {actor}")
    try:
        with ThreadPoolExecutor(4) as pool:
            return list(pool.map(one, missing.items()))
    except (OSError, KeyError, zipfile.BadZipFile) as e:
        raise PipelineError(f"Could not fetch the recordings of {actor}: {e}. Run the same command again") from e


def alike(person: dict, but: set[str]) -> list[str]:
    """Native English speakers of about that sex and age, those of the right age first."""
    people = json.loads((Path(__file__).parent / "ears.json").read_text())
    ages = AGES.get(person.get("age", ""), ("26-35", "36-45"))
    fits = [k for k, p in people.items() if p["english"] and p["age"] in ages and person.get("gender") in (p["gender"], "unknown") and f"ears:{k}" not in but]
    return [f"ears:{k}" for k in sorted(fits, key=lambda k: (ages.index(people[k]["age"]), k))]


def take(folder: Path, emotion: str, intensity: int) -> Path | None:
    """The recording closest to how the line is said."""
    names = ["whisper"] if intensity <= 1 else []
    # A mild line in an extreme recording sounds overacted, so emotion needs some force behind it.
    if intensity >= 3 or emotion in ("sad", "embarrassed"):
        names.append(emotion)
    return next((f for n in [*names, "neutral"] if (f := folder / f"{n}.wav").exists()), None)
