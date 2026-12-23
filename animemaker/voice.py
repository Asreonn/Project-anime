"""Give every spoken line one stable voice and measure how long it really lasts."""
from __future__ import annotations

import re
import shutil
import wave
from pathlib import Path

import numpy as np

from . import audio, casting, comfy, series
from .core import Config, PipelineError, digest, file_hash, log, require_memory, run_cmd, run_worker

SPOKEN = ("dialogue", "thought", "narration")
# Emotion -> (expressiveness offset, guidance). Lower guidance slows the delivery down.
DELIVERY = {"angry": (0.25, 0.35), "surprised": (0.2, 0.4), "afraid": (0.2, 0.4), "happy": (0.1, 0.5),
            "tense": (0.1, 0.4), "sad": (0.05, 0.35), "calm": (-0.1, 0.5)}


def spoken_text(line: dict) -> str:
    """Text for the synthesiser; empty for "...", "?" and other wordless balloons."""
    text = (line.get("spoken") or line["text"]).strip().strip('"“”')
    return text if any(c.isalnum() for c in text) else ""


def pitch_for(speaker: str, cast: dict[str, dict], order: list[str]) -> float:
    """Semitone offset that keeps characters apart while they share the built-in voice."""
    if speaker in ("narrator", "unknown") or speaker not in cast:
        return 0.0
    c = cast[speaker]
    base = {"male": -2.5, "female": 2.0}.get(c["gender"], 0.0) + {"child": 3.0, "old": -1.0}.get(c["age"], 0.0)
    same = [s for s in order if s in cast and cast[s]["gender"] == c["gender"]]
    return round(base + (0.0, 1.0, -1.0, 1.8, -1.8)[same.index(speaker) % 5 if speaker in same else 0], 2)


def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def reference_for(config: Config, slug: str, speaker: str, line: dict | None = None, actor: str | None = None) -> Path | None:
    """A recording you supplied wins, then the cast actor in the emotion of the line, then a designed voice."""
    folder = config.path("voices") / slug
    line = line or {}
    # Kept per actor, so that recasting a character cannot mix two people.
    acted = casting.take(folder / "actors" / actor.replace(":", "-"), line.get("emotion", "neutral"),
                         line.get("intensity", 3)) if actor else None
    return next((f for f in (folder / f"{speaker}.wav", acted, folder / "designed" / f"{speaker}.wav") if f and f.exists()), None)


def actor_of(config: Config, slug: str, profile: dict, speaker: str) -> str | None:
    """The real person cast for a character, with their recordings on disk."""
    actor = (series.voice_of(profile, speaker) or {}).get("actor")
    if actor and not (config.path("voices") / slug / f"{speaker}.wav").exists():
        casting.fetch(actor, config.path("voices") / slug / "actors" / actor.replace(":", "-"))
    return actor


# Share of a line that must be understood when the result is transcribed again.
ACCEPT = 0.9
# Lines with these feelings are acted this many times; the most worked-up clean take wins.
STRONG, TAKES = ("angry", "afraid", "surprised", "disgusted", "happy"), 4
TEMPO = {"very_slow": 0.86, "slow": 0.93, "normal": 1.0, "fast": 1.07, "very_fast": 1.14}
LOUDNESS = {1: "in a whisper", 2: "softly", 3: "at a normal speaking level", 4: "with a raised voice", 5: "shouting"}


def delivery(config: Config, profile: dict, line: dict) -> tuple[float, float]:
    """Expressiveness and guidance: the character's own manner, shaded by the emotion and force of the line."""
    own = series.voice_of(profile, line["speaker"]) or {"expressiveness": config["voice"]["exaggeration"], "guidance": 0.5}
    boost, guidance = DELIVERY.get(line["emotion"], (0.0, 0.5))
    boost += {1: -0.1, 2: -0.05, 4: 0.12, 5: 0.25}.get(line.get("intensity", 3), 0.0)
    return round(min(1.2, max(0.25, own["expressiveness"] + boost)), 2), round(max(0.2, own["guidance"] + guidance - 0.5), 2)


def acting(line: dict) -> str:
    """The line's direction in words, for H3."""
    pace = line.get("pace", "normal").replace("_", " ")
    parts = [line["emotion"] if line["emotion"] != "neutral" else "", LOUDNESS.get(line.get("intensity", 3), ""),
             f"at a {pace} pace" if pace != "normal" else "", (line.get("delivery") or "").strip().rstrip(".")]
    return ", ".join(p for p in parts if p)


WORDLESS = re.compile(r"\W*(a{2,}r*g*h*|a+h{2,}|(h?a+h+\W*)+|k?y+a+h*|e{2,}k+|n?o{3,}|u+g+h+|g?y?a+r+g+h*)\W*", re.I)
GOOD = 6            # what the critic has to give a recording


def wordless(line: dict) -> str | None:
    """The recording that serves a cry without words; speech synthesis groans it like a lift announcement."""
    if not WORDLESS.fullmatch(spoken_text(line)):
        return None
    return "scream" if line["emotion"] in ("afraid", "surprised", "tense") else "yell" if line["emotion"] == "angry" else "pain"


def pitch(wav: Path) -> float:
    """Median pitch of the voiced parts, in Hz; 0 if there are none."""
    from . import audio
    x, found = audio.load(wav).mean(1)[::3], []
    for i in range(0, len(x) - 1024, 400):
        w = x[i:i + 1024]
        if np.sqrt((w ** 2).mean()) < 0.01:
            continue
        a = np.fft.irfft(np.abs(np.fft.rfft((w - w.mean()) * np.hanning(1024), 2048)) ** 2)[:400]
        k = 32 + int(np.argmax(a[32:230]))
        if a[k] > 0.4 * a[0]:
            found.append(16000 / k)
    return float(np.median(found)) if found else 0.0


def raised(config: Config, slug: str, wav: Path, actor: str | None, profile: dict, speaker: str) -> float | None:
    """How much higher a line is spoken than the actor speaks when calm."""
    calm = config.path("voices") / slug / "actors" / (actor or "none").replace(":", "-") / "neutral.wav"
    if not calm.exists() or not (low := pitch(calm)) or not (high := pitch(wav)):
        return None
    return high / low / 2 ** ((series.voice_of(profile, speaker) or {}).get("younger", 0.0) / 12)


def synthesize(config: Config, script: dict, cache: Path, work: Path, slug: str, profile: dict, again: dict[str, int] | None = None) -> dict:
    """line id -> {"wav", "seconds"}. Every line is heard by the critic; what sounds flat is acted again, other ways, and if a character
    keeps failing, somebody else of that sex and age gets the part. again: lines the critic sent back after the screening, and how often."""
    if config["voice"]["engine"] == "h3":
        return synthesize_h3(config, script, cache, work, slug, profile)
    from . import critic
    cast, again = script["characters"], again or {}
    lines = [l for p in script["panels"] if p["kind"] == "story" for l in p["lines"] if l["type"] in SPOKEN and spoken_text(l)]
    order = list(dict.fromkeys(l["speaker"] for l in lines))
    actors = {s: actor_of(config, slug, profile, s) for s in order}
    best: dict[str, tuple[int, Path, str]] = {}

    def act(todo: list[dict], ways: list[dict], who: dict[str, str | None]) -> None:
        """Speak these lines in each of these ways and keep the best of everything heard so far."""
        made = speak(config, [(l, w, who[l["speaker"]]) for l in todo for w in ways], cache, work, slug, profile, cast, order)
        verdicts = [critic.judge_voice(h, l, cast.get(l["speaker"], {}), None if wordless(l) else raised(config, slug, wav, who[l["speaker"]], profile, l["speaker"]))
                    for (l, wav), h in zip(made, critic.hear(config, [wav for _, wav in made], cache))]
        for (l, wav), heard in zip(made, verdicts):
            if l["id"] not in best or heard["score"] > best[l["id"]][0]:
                best[l["id"]] = heard["score"], wav, heard["note"]

    act([l for l in lines if not again.get(l["id"])], [{}], actors)
    failing = lambda: [l for l in lines if l["id"] not in best or best[l["id"]][0] < GOOD]
    for n in range(2):
        if weak := failing():
            log(f"voice: acting {len(weak)} lines again")
            act(weak, [{**w, "seed": 100 + 40 * n + 200 * again.get(l_max(again, weak), 0) + 10 * i} for i, w in enumerate(WAYS[n])], actors)
    for speaker in order:
        own, mine = series.voice_of(profile, speaker) or {}, [l for l in lines if l["speaker"] == speaker]
        weak = [l for l in failing() if l["speaker"] == speaker and not wordless(l)]
        if len(weak) * 2 <= len(mine) or own.get("fixed") or speaker not in cast:
            continue
        taken = {a for a in actors.values() if a}
        old, results = {l["id"]: best[l["id"]] for l in mine}, []
        for other in casting.alike(cast[speaker], taken)[:4]:
            log(f"voice: trying {other} for {speaker}")
            for l in mine:
                best.pop(l["id"], None)
            act(weak[:2], [{}, WAYS[0][0]], {speaker: other})
            results.append((sum(best[l["id"]][0] for l in weak[:2]) / len(weak[:2]), other))
        score, other = max(results, default=(0, None))
        before = sum(old[l["id"]][0] for l in weak[:2]) / len(weak[:2])
        best.update(old)
        if other and score > before + 0.9:
            log(f"voice: {speaker} is played by {other} from now on ({before:.1f} -> {score:.1f})")
            actors[speaker] = other
            if series.voice_of(profile, speaker):
                series.set_actor(slug, speaker, other)
            for l in mine:
                best.pop(l["id"], None)
            act(mine, [{}], actors)
            if weak := [l for l in failing() if l["speaker"] == speaker]:
                act(weak, WAYS[0] + WAYS[1], actors)
    for l in failing():
        log(f"voice: {l['id']} stays weak, {best[l['id']][0]}/10: {best[l['id']][2][:100]}")
    return {l["id"]: {"wav": str(best[l["id"]][1]), "speaker": l["speaker"], "seconds": round(wav_seconds(best[l["id"]][1]), 3)} for l in lines}


# Other ways to act a line: how much more expressive, how loosely the text is followed, and whose mood the reference has.
WAYS = [[{"more": 0.25, "guidance": -0.15, "mood": "angry"}, {"more": 0.35, "guidance": -0.2, "mood": "pain"}, {"more": 0.1, "guidance": 0.0, "mood": "tense"}],
        [{"more": 0.55, "guidance": -0.25, "mood": "angry"}, {"more": 0.4, "guidance": -0.2, "mood": "afraid"}, {"more": 0.45, "guidance": -0.25, "mood": "surprised"}]]


def l_max(again: dict[str, int], lines: list[dict]) -> str:
    return max((l["id"] for l in lines), key=lambda i: again.get(i, 0))


def speak(config: Config, wanted: list[tuple[dict, dict, str | None]], cache: Path, work: Path, slug: str, profile: dict, cast: dict, order: list[str]) -> list[tuple[dict, Path]]:
    """(line, way of acting, actor) -> the line's recording, for each."""
    v, jobs, out, pending = config["voice"], [], [], {}
    folder = config.path("voices") / slug / "actors"
    for l, way, actor in wanted:
        if actor:
            casting.fetch(actor, folder / actor.replace(":", "-"))
        if (kind := wordless(l)) and actor and (cry := folder / actor.replace(":", "-") / f"{kind}.wav").exists():
            final = cache / f"cry-{digest('cry', 2, file_hash(cry))}.wav"
            if not final.exists():
                from . import audio
                sound = audio.one_event(audio.load(cry), longest=2.6)
                # The breath runs out instead of being cut off; the length stays, for the shots are timed to it.
                audio.save(cache / "cry.tmp.wav", audio.edges(sound, 0.0, min(0.8, len(sound) / audio.RATE * 0.45)))
                run_cmd(["ffmpeg", "-y", "-v", "error", "-i", cache / "cry.tmp.wav", "-ar", 48000, "-ac", 1, "-c:a", "pcm_s16le", final])
            out.append((l, final))
            continue
        loud = l.get("intensity", 3) >= 4
        moody = {**l, "emotion": way["mood"], "intensity": max(3, l.get("intensity", 3))} if way.get("mood") and (loud or way["mood"] == "tense") else l
        ref = reference_for(config, slug, l["speaker"], moody, actor)
        exaggeration, guidance = delivery(config, profile, l)
        spec = {"text": series.pronounce(profile, spoken_text(l)) if v["language"] == "en" else spoken_text(l),
                "exaggeration": round(min(1.6, exaggeration + way.get("more", 0.0)), 2), "cfg_weight": round(max(0.1, guidance + way.get("guidance", 0.0)), 2),
                "seed": way.get("seed", 11)}
        if l["emotion"] in STRONG or loud:
            spec["takes"] = TAKES if not way else 2
        raw = cache / f"tts-{digest('tts', v['language'], spec, file_hash(ref) if ref else None)}.wav"
        own = series.voice_of(profile, l["speaker"])
        younger = (own or {}).get("younger", 0.0) if ref else 0.0
        semitones = younger if ref else own["pitch"] if own else pitch_for(l["speaker"], cast, order)
        tempo = TEMPO.get(l.get("pace"), 1.0)
        final = cache / f"voice-{digest(2, raw.name, semitones, tempo, *(['younger'] if younger else []))}.wav"
        out.append((l, final))
        pending[final] = (raw, semitones, tempo, bool(younger))
        if not raw.exists() and not final.exists() and all(j["out"] != str(raw) for j in jobs):
            jobs.append({**spec, "reference": str(ref) if ref else None, "out": str(raw)})
    if jobs:
        require_memory(config, "tts")
        for name in ("t3_mtl23ls_v3.safetensors", "s3gen.pt", "ve.pt"):
            config.model(f"tts/chatterbox/{name}")
        log(f"voice: {len(jobs)} recordings")
        report = run_worker(config.path("tts_python"), "tts", {
            "model": str(config.model("tts/chatterbox")), "listener": str(config.model("tts/whisper-base")),
            "accept": ACCEPT, "language": v["language"], "lines": jobs}, work, config)
        for j in jobs:
            r = report.get(j["out"], {"score": 1.0})
            if r["score"] < ACCEPT:
                log(f"voice: {j['text'][:60]!r} was understood as {r['heard'][:60]!r}")
    for final, (raw, semitones, tempo, younger) in pending.items():
        if not final.exists():
            finish(raw, final, semitones, tempo, younger=younger)
    return out


def finish(raw: Path, final: Path, semitones: float = 0.0, tempo: float = 1.0, skip: float = 0.0, younger: bool = False) -> None:
    """Drop the first `skip` seconds, trim silence, shift pitch and tempo, and store as 48 kHz mono.

    `younger` moves the resonances of the throat along with the pitch, which makes an adult sound like a girl."""
    trim = "silenceremove=start_periods=1:start_threshold=-58dB:start_silence=0.09"        # softer starts lose their first syllable
    chain = [trim, "areverse", trim, "areverse"]
    if semitones or tempo != 1.0:
        chain.append(f"rubberband=pitch={2 ** (semitones / 12):.5f}:tempo={tempo}:formant={'shifted' if younger else 'preserved'}")
    tmp = final.with_suffix(".tmp.wav")
    run_cmd(["ffmpeg", "-y", "-v", "error", "-ss", f"{skip:.3f}", "-i", raw, "-af", ",".join(chain),
             "-ar", 48000, "-ac", 1, "-c:a", "pcm_s16le", tmp])
    shutil.move(tmp, final)


# --- H3 as the actor ---------------------------------------------------------

def reference_head(reference: Path, cache: Path) -> tuple[Path, float]:
    """The first phrase of a reference, cut at its quietest moment between 2.2 and 4.5 seconds."""
    sound = audio.load(reference)
    k = audio.RATE // 20
    loud = np.sqrt((sound[:len(sound) // k * k].reshape(-1, k * 2) ** 2).mean(axis=1))
    lo, hi = 44, min(90, len(loud) - 2)
    cut = lo + int(np.argmin(np.convolve(loud, np.ones(3) / 3, "same")[lo:hi])) if hi > lo else len(loud)
    head = cache / f"head-{digest(file_hash(reference), cut)}.wav"
    if not head.exists():
        audio.save(head, audio.level(audio.edges(sound[:cut * k], 0.0, 0.03), audio.SPEECH))
    return head, cut * k / audio.RATE


def reading_seconds(text: str, pace: str) -> float:
    return (0.9 + len(text.split()) / 2.4 + 0.25 * sum(text.count(c) for c in ",.!?")) / TEMPO.get(pace, 1.0)


def line_prompt(line: dict, voice: str, text: str) -> str:
    return ("integrated_multimodal_description: [Shot 1] 2D-animated, a plain dark grey background with nobody visible. "
            f"The camera holds a static shot. In a quiet room, {voice} (S1) is heard in an off-screen voiceover. After a short "
            f"breath the same speaker (S1), completely in character, {acting(line)}, says like a real person in the middle of a "
            f"scene and not like someone reading aloud: <d>[English] {text}</d> Then silence.\n\n"
            "overall_soundscape: A silent room with nothing but the natural breath of the speaker.\n\nnon_diegetic_music: N/A")


def synthesize_h3(config: Config, script: dict, cache: Path, work: Path, slug: str, profile: dict) -> dict:
    """H3 hears the start of a character's reference voice and goes on speaking the line in it."""
    if config["voice"]["language"] != "en":
        raise PipelineError("voice.engine = \"h3\" speaks English here; use chatterbox for other languages")
    lines = [l for p in script["panels"] if p["kind"] == "story" for l in p["lines"] if l["type"] in SPOKEN and spoken_text(l)]
    actors = {s: actor_of(config, slug, profile, s) for s in {l["speaker"] for l in lines}}
    missing = sorted(s for s, a in actors.items() if reference_for(config, slug, s, actor=a) is None)
    if missing:
        raise PipelineError(f"No reference voice for {', '.join(missing)}. Run ./anime voices --only {' '.join(missing)}, "
                            "or add the character to the series profile first")
    result = {}
    with comfy.Comfy(config, work / "comfy-voice.log") as server:
        for i, l in enumerate(lines, 1):
            head, start = reference_head(reference_for(config, slug, l["speaker"], l, actors[l["speaker"]]), cache)
            text = spoken_text(l)
            voice = (series.voice_of(profile, l["speaker"]) or {"description": "the speaker"})["description"]
            prompt = line_prompt(l, voice, text)
            want = int((start + reading_seconds(text, l.get("pace", "normal")) + 0.6) * 24)
            frames = min(362, max(124, want) + (5 - max(124, want)) % 17)
            final = cache / f"h3voice-{digest('h3voice', 1, prompt, head.name, frames)}.wav"
            if not final.exists():
                log(f"voice: H3 line {i}/{len(lines)}, {l['speaker']}: {text[:60]}")
                files = server.run(comfy.h3_graph(prompt, 320, 192, frames, 20, 41, speech=comfy.upload(head), keep_audio=True))
                sound = next((f for f in files if f.suffix == ".flac"), None)
                if sound is None:
                    raise PipelineError(f"H3 returned no sound for {l['id']}")
                finish(sound, final, skip=start)
                for f in files:
                    f.unlink(missing_ok=True)
                if wav_seconds(final) < 0.3:
                    final.unlink()
                    raise PipelineError(f"H3 stayed silent on {l['id']}; use voice.engine = \"chatterbox\" for this scene")
            result[l["id"]] = {"wav": str(final), "speaker": l["speaker"], "seconds": round(wav_seconds(final), 3)}
    return result


# --- voice design ------------------------------------------------------------

SAMPLE = ("I have walked this road before, and I remember every stone of it. "
          "Stay close to me tonight, and tell me what you see.")


def design_prompt(description: str) -> str:
    return ("integrated_multimodal_description: [Shot 1] 2D-animated, a plain dark grey background with nobody visible. "
            f"The camera holds a static shot. In a silent studio, {description} (S1) says in an off-screen voiceover, "
            f"close to the microphone: <d>[English] {SAMPLE}</d>\n\n"
            "overall_soundscape: Complete silence apart from the single speaking voice.\n\nnon_diegetic_music: N/A")


def design(config: Config, slug: str, profile: dict, only: list[str], redo: bool, log_file: Path) -> list[Path]:
    """Let H3 invent one original voice per character; Chatterbox then uses it as its reference."""
    wanted = {c["id"]: c["voice"] for c in profile["characters"]}
    if profile.get("narrator"):
        wanted["narrator"] = profile["narrator"]
    if not wanted:
        raise PipelineError("This comic has no profile yet; run ./anime research first")
    unknown = set(only) - set(wanted)
    if unknown:
        raise PipelineError(f"Unknown characters: {', '.join(sorted(unknown))}. Known: {', '.join(wanted)}")
    out = config.path("voices") / slug / "designed"
    out.mkdir(parents=True, exist_ok=True)
    made = []
    with comfy.Comfy(config, log_file) as server:
        for cid, voice in wanted.items():
            target = out / f"{cid}.wav"
            if (only and cid not in only) or (target.exists() and not redo):
                continue
            # A redo asks for a different take, so it needs a different seed.
            takes = len(list(out.glob(f"{cid}.take*.wav"))) + target.exists()
            log(f"voices: designing {cid}")
            files = server.run(comfy.h3_graph(design_prompt(voice["description"]), 320, 192, 192, 20, 100 + takes, keep_audio=True))
            sound = [f for f in files if f.suffix == ".flac"]
            if not sound:
                raise PipelineError(f"H3 returned no sound for {cid}")
            if target.exists():
                target.rename(out / f"{cid}.take{takes}.wav")
            finish(sound[0], target, 0.0)
            for f in files:
                f.unlink(missing_ok=True)
            if wav_seconds(target) < 3:
                log(f"voices: {cid} came out very short; listen to it and use --redo {cid} if it is unusable")
            made.append(target)
    return made
