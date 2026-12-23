"""Effects, ambience, music and the final mix. Every layer is also written as its own WAV."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

from .comfy import Comfy, music_graph, sfx_graph
from .core import Config, digest, log, run_cmd

RATE = 48000
SPEECH = -19.0   # every clip starts at speech level; the config offsets are relative to it
FORCEFUL = {"faint": None, "soft": -9.0, "medium": -4.0, "loud": 0.0}   # dB of an effect; faint ones only tell H3 what moves
HUMAN = {"scream": "nonverbal_screaming", "crying": "nonverbal_crying", "yell": "nonverbal_yelling"}      # wordless sounds of the cast voices
FORCE = {1: -8.0, 2: -4.0, 4: 2.5, 5: 5.0}   # dB for a whisper up to a shout
MUSIC = {   # mood -> (tags, bpm, key)
    "nightmare": ("dark ambient horror drone, deep sub bass, slow dissonant string cluster swelling, distant rumble, no melody, no beat, no plucked strings", 60, "C minor"),
    "memory": ("very quiet, distant, sparse ambient pad with a few faint high piano notes, cold, fragile, no beat", 60, "E minor"),
    "legend": ("solemn epic choir and low brass, slow, ancient, ceremonial", 66, "D minor"),
}
MUSIC |= {   # mood -> (tags, bpm, key)
    "mysterious": ("mysterious dark fantasy underscore, low strings, distant choir, sparse single harp notes, no drums, no beat", 60, "D minor"),
    "calm": ("gentle fantasy underscore, warm strings, soft piano, acoustic guitar, peaceful", 76, "G major"),
    "epic": ("epic orchestral fantasy, french horns, taiko drums, choir, rising strings", 96, "D minor"),
    "tense": ("tense quiet film underscore, long low string tremolo, single dark piano notes, slowly rising unease, no drums, no beat, no plucked strings", 66, "C minor"),
    "comedic": ("playful light orchestral, pizzicato strings, bassoon, glockenspiel, whimsical", 112, "C major"),
    "melancholic": ("melancholic solo piano and cello, slow, intimate, sorrowful", 64, "A minor"),
    "romantic": ("tender romantic orchestral, piano, violin, warm strings, delicate", 72, "F major"),
    "action": ("driving orchestral action, fast strings, brass hits, heavy percussion", 132, "E minor"),
}


def load(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


def save(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(data, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def db(value: float) -> float:
    return 10 ** (value / 20)


def from_afar(x: np.ndarray) -> np.ndarray:
    """A voice from outside the picture: a little dull, and with the room around it."""
    size, out = 9, x.copy()
    smooth = np.stack([np.convolve(x[:, c], np.ones(size) / size, "same") for c in range(x.shape[1])], 1)
    out = np.concatenate([0.35 * x + 0.65 * smooth, np.zeros((RATE // 2, x.shape[1]), x.dtype)]).astype(np.float32)
    dry = out.copy()
    for ms, gain in ((31, 0.34), (57, 0.26), (89, 0.2), (137, 0.14), (211, 0.09), (307, 0.05)):
        d = RATE * ms // 1000
        out[d:] += gain * dry[:-d]
    return out


def level(x: np.ndarray, target_db: float) -> np.ndarray:
    """Bring a clip to a target loudness (RMS of its louder half) without clipping."""
    if not len(x):
        return x
    k = RATE // 10
    n = max(1, len(x) // k)
    rms = np.sort(np.sqrt((x[:n * k].reshape(n, -1) ** 2).mean(axis=1) if len(x) >= k else np.array([(x ** 2).mean()])))
    loud = float(rms[len(rms) // 2:].mean())
    if loud < 1e-5:
        return x * 0
    return x * min(db(target_db) / loud, 0.95 / float(np.abs(x).max()))


def edges(x: np.ndarray, fade_in: float, fade_out: float) -> np.ndarray:
    x = x.copy()
    for seconds, part in ((fade_in, slice(None)), (fade_out, slice(None, None, -1))):
        k = min(len(x), int(seconds * RATE))
        if k:
            x[part][:k] *= np.linspace(0, 1, k, dtype=np.float32)[:, None]
    return x


def one_event(x: np.ndarray, longest: float = 1.8, below: float = 32.0) -> np.ndarray:
    """The strongest single event of a clip. The model fills its five seconds by repeating a thud or a rustle again and again."""
    k = RATE // 50
    n = len(x) // k
    if n < 5:
        return x
    env = 10 * np.log10((x[:n * k].reshape(n, -1) ** 2).mean(axis=1) + 1e-10)
    peak = int(env.argmax())
    floor, first, last = env[peak] - below, peak, peak
    while first > 0 and peak - first < 15 and env[first - 1] > floor:
        first -= 1
    while last + 1 < n and (last - first) / 50 < longest and env[last + 1:last + 7].max() > floor:
        # A new rise after a dip is the next event, not the tail of this one.
        dip = env[max(peak, last - 8):last + 1].min()
        if last - peak > 12 and dip < env[peak] - 18 and env[last + 1:last + 5].max() > dip + 9:
            break
        last += 1
    first = max(0, first - 1)                               # keep the attack out of the fade
    return edges(x[first * k:(last + 1) * k], 0.005, min(0.35, (last - peak + 1) / 50 * 0.6))


def without_end(x: np.ndarray, below: float = 26.0) -> np.ndarray:
    """Cut a piece of music where it dies away: the model likes to finish early, and the rest of the scene would be silent."""
    k = RATE // 2
    n = len(x) // k
    if n < 8:
        return x
    env = 10 * np.log10((x[:n * k].reshape(n, -1) ** 2).mean(axis=1) + 1e-10)
    heard = np.flatnonzero(env > np.median(np.sort(env)[n // 2:]) - below)
    return x[:(heard[-1] + 1) * k] if len(heard) and heard[-1] + 1 >= 8 else x


def loop(x: np.ndarray, length: int, cross: float = 1.0) -> np.ndarray:
    """Repeat with equal-power crossfades until `length` samples."""
    k = min(int(cross * RATE), len(x) // 3)
    if len(x) >= length or k == 0:
        return x[:length]
    t = np.linspace(0, np.pi / 2, k, dtype=np.float32)[:, None]
    out = x
    while len(out) < length:
        out = np.concatenate([out[:-k], out[-k:] * np.cos(t) + x[:k] * np.sin(t), x[k:]])
    return out[:length]


def add(track: np.ndarray, clip: np.ndarray, at: float) -> None:
    i = int(round(at * RATE))
    if 0 <= i < len(track):
        clip = clip[:len(track) - i]
        track[i:i + len(clip)] += clip


def spans(shots: dict, field: str, minimum: float = 0.0, apart: str | None = None) -> list[tuple[str, float, float]]:
    """Merge neighbouring shots with the same value. Runs shorter than `minimum` join their neighbour, and the
    value that lasts longest names the whole run, so that one calm opening shot cannot score a quarrel. Runs never join across a
    change of the field `apart`."""
    fps, runs, side, borders = shots["fps"], [], object(), set()
    for s in shots["shots"]:
        length = s["frames"] / fps
        if apart and s.get(apart, "real") != side:
            side = s.get(apart, "real")
            borders.add(len(runs))
            runs.append({s[field]: length})
        elif runs and (length_of(runs[-1]) < minimum or [*runs[-1]] == [s[field]]):
            runs[-1][s[field]] = runs[-1].get(s[field], 0.0) + length
        else:
            runs.append({s[field]: length})
    if len(runs) > 1 and length_of(runs[-1]) < minimum and len(runs) - 1 not in borders:
        for value, length in runs.pop().items():
            runs[-1][value] = runs[-1].get(value, 0.0) + length
    out, clock = [], shots["shots"][0]["start_frame"] / fps if shots["shots"] else 0.0
    for r in runs:
        out.append((max(r, key=r.get), clock, clock + length_of(r)))
        clock += length_of(r)
    return out


def length_of(run: dict[str, float]) -> float:
    return sum(run.values())


def generate(comfy: Comfy, cache: Path, kind: str, graph: dict) -> Path:
    target = cache / f"{kind}-{digest(kind, graph)}.flac"
    if not target.exists():
        files = comfy.run(graph, timeout=1800)
        shutil.move(files[0], target)
    return target


def ducking(lines: list[tuple[float, float]], total: int, amount_db: float) -> np.ndarray:
    """Gain curve that dips under speech, with smooth 0.25 s ramps."""
    k = 480                                   # work at 100 Hz, then interpolate
    talk = np.zeros(total // k + 2, np.float32)
    for a, b in lines:
        talk[int(max(0, a - 0.15) * RATE / k):int((b + 0.25) * RATE / k) + 1] = 1
    window = np.hanning(27)
    talk = np.convolve(np.pad(talk, 13, mode="edge"), window / window.sum(), "valid")
    return np.interp(np.arange(total), np.arange(len(talk)) * k, db(amount_db) ** talk).astype(np.float32)[:, None]


def speech_track(lines: list[dict], seconds: float, cache: Path) -> Path:
    """One shot's lines laid out in time, for H3 to follow with the lips."""
    target = cache / f"speech-{digest('speech', [[l['wav'], l['at']] for l in lines], seconds)}.wav"
    if not target.exists():
        track = np.zeros((round(seconds * RATE), 2), np.float32)
        for l in lines:
            add(track, level(load(Path(l["wav"])), SPEECH), l["at"])
        save(target, track)
    return target


def effects(shots: dict) -> list[tuple[str, float, float, float, list | None]]:
    """(sound, start, seconds it goes on or 0 for one event, dB, [kind, who] of a human sound). The same lasting sound in neighbouring
    shots is one sound that runs on over the cuts."""
    fps, out, running = shots["fps"], [], {}
    for s in shots["shots"]:
        start, length, still = s["start_frame"] / fps, s["frames"] / fps, {}
        for i, text in enumerate(s["sounds"]):
            force = FORCEFUL[s["sounds_loud"][i] if "sounds_loud" in s else "medium"]
            human = s["sounds_human"][i] if "sounds_human" in s else None
            if force is None and not human:
                continue
            at = max(0.0, start + (s["sounds_at"][i] if "sounds_at" in s else 0.1 + 0.5 * i))
            if "sounds_last" in s and s["sounds_last"][i] and not human:
                if text in running:
                    n = running[text]
                    out[n] = (text, out[n][1], start + length - out[n][1], max(out[n][3], force), None)
                else:
                    n = len(out)
                    out.append((text, at, start + length - at, force, None))
                still[text] = n
            elif not (human and any(h == human and at - t < 3.5 for _, t, _, _, h in out)):         # one scream over the cut, not two
                out.append((text, at, 0.0, force or 0.0, human))
        running = still
    return out


def chosen(comfy: Comfy, config: Config, cache: Path, kind: str, graph, seed: int, wanted: str) -> Path:
    """The first of three attempts that passes the critic's ear, or the best of them."""
    from . import critic
    best = None
    for n in range(3):
        clip = generate(comfy, cache, kind, graph(seed + 7 * n))
        heard = critic.listen(config, [(clip, wanted)], cache)[0]
        if best is None or heard["score"] > best[0]:
            best = heard["score"], clip
        if heard["score"] >= 6:
            break
        log(f"  heard {heard['score']}/10: {heard['note'][:120]}")
    return best[1]


def build(config: Config, shots: dict, cache: Path, out: Path, log_file: Path, spoken: dict[str, Path],
          voices: dict[tuple, Path] | None = None, again: int = 0) -> Path:
    """spoken: shot id -> sound of the shots in which H3 did the talking. voices: (kind, who) -> a wordless human sound.
    again: how often the critic has already sent the music back."""
    c, fps = config["sound"], shots["fps"]
    total = round(shots["frames"] / fps * RATE)
    stems = {k: np.zeros((total, 2), np.float32) for k in ("dialogue", "effects", "ambience", "music")}
    talk = []
    for s in shots["shots"]:
        start = s["start_frame"] / fps
        if s["id"] in spoken:
            own = load(spoken[s["id"]])[:round(s["frames"] / fps * RATE)]
            add(stems["dialogue"], edges(level(own, SPEECH), 0.02, 0.1), start)
        for l in s["lines"]:
            if s["id"] not in spoken:
                voice = load(Path(l["wav"]))
                add(stems["dialogue"], level(from_afar(voice) if l.get("away") else voice, SPEECH + FORCE.get(l.get("intensity", 3), 0.0)), start + l["at"])
            talk.append((start + l["at"], start + l["at"] + l["seconds"]))
    # ACE-Step's text encoder fails in cuDNN on the CUDA 13 build, so sound stays on ComfyUI's own environment.
    with Comfy(config, log_file, fast=False) as comfy:
        if c["sfx"]:
            for text, at, length, force, human in effects(shots):
                log(f"sound: {at:.1f}s {text}")
                if human:
                    if not (own := (voices or {}).get(tuple(human))):
                        continue
                    clip = one_event(load(own), longest=2.8)
                else:
                    clip = load(chosen(comfy, config, cache, "sfx", lambda seed: sfx_graph(text, 5.0, seed), 21, f"a sound effect: {text}"))
                    clip = loop(clip, int(length * RATE)) if length else one_event(clip)
                loud = np.flatnonzero(np.abs(clip).max(1) > 0.1 * np.abs(clip).max())
                clip = clip[max(0, loud[0] - RATE // 50):] if len(loud) else clip       # the event starts on time
                add(stems["effects"], edges(level(clip, SPEECH + force), 0.005, min(0.5, len(clip) / RATE / 3)), at)
            for text, a, b in spans(shots, "ambience"):
                if text:
                    clip = level(load(chosen(comfy, config, cache, "sfx", lambda seed: sfx_graph(f"continuous background ambience, {text}", 14.0, seed), 22,
                                             f"a steady, unobtrusive background without music or single loud events: {text}")), SPEECH)
                    add(stems["ambience"], edges(loop(clip, int((b - a) * RATE)), 0.6, 0.6), a)
        if c["music"]:
            scored = {**shots, "shots": [{**s, "mood": s["layer"] if s.get("layer", "real") in MUSIC else s["mood"]} for s in shots["shots"]]}
            for mood, a, b in spans(scored, "mood", 20.0, "layer"):
                tags, bpm, key = MUSIC[mood]
                seconds = float(min(180, max(30, round(b - a + 2))))
                log(f"music: {mood}, {seconds:.0f}s")
                clip = load(chosen(comfy, config, cache, "music", lambda seed: music_graph(f"instrumental, {tags}", seconds, bpm, key, seed), 31 + 100 * again,
                                   f"film music, {mood}: {tags}. It lies under a scene of an anime; nothing cheerful or quirky unless asked for"))
                add(stems["music"], edges(loop(level(without_end(clip), SPEECH), int((b - a) * RATE), 3.0), 0.3 if b - a < 12 else 1.0, min(1.6, (b - a) / 4)), a)
    duck = ducking(talk, total, c["duck_db"])
    mix = stems["dialogue"] * db(c["dialogue_db"])
    stems["effects"] *= db(c["sfx_db"])
    stems["ambience"] *= db(c["ambience_db"]) * np.sqrt(duck)
    stems["music"] *= db(c["music_db"]) * duck
    for name, stem in stems.items():
        save(out / "stems" / f"{name}.wav", stem)
        if name != "dialogue":
            mix = mix + stem
    save(out / "mix.raw.wav", mix * min(1.0, 0.98 / max(1e-6, float(np.abs(mix).max()))))
    master(out / "mix.raw.wav", out / "mix.wav", c["lufs"])
    return out / "mix.wav"


def loudness(path: Path) -> float:
    err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-af", "loudnorm=print_format=json", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    found = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err)
    return float(json.loads(found[0])["input_i"]) if found else float("-inf")


def master(src: Path, dst: Path, target: float) -> None:
    """One constant gain to the target loudness, then a -1 dB limiter: no pumping."""
    measured = loudness(src)
    gain = float(np.clip(target - measured, -20, 24)) if np.isfinite(measured) and measured > -69 else 0.0
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", src, "-af",
             f"volume={gain:.2f}dB,alimiter=limit=0.891:level=false:latency=true", "-ar", RATE, "-c:a", "pcm_s16le", dst])
    src.unlink()
