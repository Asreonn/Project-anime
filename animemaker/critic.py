"""The audience before the audience: somebody who watches the finished cut and hears every sound, and says what has to be done again."""
from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image

from . import analyze
from .core import Config, digest, file_hash, log, read_json, run_cmd, write_json

PASS = 7            # a scene below this goes back to work
KINDS = ["picture", "acting", "continuity", "rhythm", "voice", "effect", "music"]

WATCH = """You are a demanding film critic and the last person to see this anime scene before its audience. You get the finished cut with its
sound, the comic pages it adapts (columns from left to right, each from top to bottom), the known characters, and a table of its shots.
Watch it as a viewer would, at normal speed and with sound. Then compare it with the pages.
Judge: does the feeling of the pages arrive, and grow; does every important moment of the pages happen and hit; rhythm (panic is cut fast,
grief is held); do people keep face, hair, age, sex and clothes, and rooms their walls, doors and windows, from cut to cut; do voices sound
like living people of that sex and age who mean what they say at that volume; does every breath, step and blow that is seen also sound,
at that moment and as often, and nothing sound that is not there; does the music carry the feeling instead of working against it.
The dialogue is in English with Turkish subtitles on purpose. Do not mention that.
score: 9 would hold up on television, 7 good, 5 a viewer is thrown out of it once, 3 several times, 1 laughable. Be strict and honest.
problems: everything that has to be done again, worst first; none if there is nothing. shot: its id from the table. kind: picture (drawing
faults), acting (what people do or show), continuity, rhythm (length, order, a missing or needless shot), voice, effect, music.
what: the fault in one sentence with the time. fix: what to do instead, one or two sentences a director can carry out."""

HEAR = """You are a sound engineer with a trained ear. Describe recordings of which you know nothing; do not guess what they are for.
kind: voice, cry (human, without words), effect, ambience or music. what: what is heard, in a few words; for music its tempo, instruments and mood.
sex and age of a voice as they sound: man, woman, girl, boy, or none. feeling: the one that is really in the voice or the music, not the one
the words suggest; a calm reading of "help!" is calm. energy: 1 whisper, 2 soft, 3 ordinary talk, 4 raised voice, 5 shouting or screaming; for
music 1 still to 5 driving. natural: 1-10; 10 a real person or a real recording, 7 a good actor with small flaws, 5 clearly synthetic reading, 2 robot.
faults: garbled or added words, clicks, wrong stress, sudden end, unwanted music or voices; empty if none."""
FEELINGS = ["neutral", "calm", "happy", "playful", "sad", "angry", "afraid", "surprised", "tense", "embarrassed", "disgusted", "solemn", "menacing", "hurt"]
FLAT = ("neutral", "calm")

FITS = """You supervise the sound of an anime. An engineer who did not know the order has described some recordings. Compare each description with
what was ordered. score 1-10: 9 exactly that, 6 usable, 3 something else, 1 ruins the scene; cheerful, bouncy or driving music under dread,
grief or tension is 1, a drum beat that nobody ordered at most 4. note: the reason in a few words."""


def pages(strip: Image.Image, panels: list[dict], cache: Path) -> Image.Image:
    """The stretch of the comic a cut adapts, folded into columns."""
    top, bottom = min(p["box"][1] for p in panels), max(p["box"][3] for p in panels)
    columns = max(1, min(8, round((bottom - top) / (strip.width * 3.2))))
    tall, wide = -(-(bottom - top) // columns), 2000 // max(columns, 3) - 8
    scale = wide / strip.width
    sheet = Image.new("RGB", (columns * (wide + 8), round(tall * scale)), "grey")
    for i in range(columns):
        part = strip.crop((0, top + i * tall, strip.width, min(bottom, top + (i + 1) * tall))).convert("RGB")
        sheet.paste(part.resize((wide, max(1, round(part.height * scale))), Image.LANCZOS), (i * (wide + 8), 0))
    sheet.thumbnail((2400, 2400), Image.LANCZOS)
    return sheet


def table(shots: dict) -> str:
    fps, rows = shots["fps"], []
    for s in shots["shots"]:
        a = s["start_frame"] / fps
        heard = ", ".join(s.get("sounds", [])) or "none"
        said = " / ".join(f"{l['speaker']}: {l['text']}" for l in s["lines"]) or "nobody speaks"
        rows.append(f"{s['id']} {a:.1f}-{a + s['frames'] / fps:.1f} s, from {s['panel']}. {said}. Effects: {heard}. Plan: {s.get('plan', '')[:420]}")
    return "\n".join(rows)


def watch(config: Config, film: Path, shots: dict, sheet: Image.Image, faces: Image.Image | None, cache: Path) -> dict:
    """The critic's verdict on a finished cut: {"score", "summary", "problems": [{"shot", "kind", "what", "fix"}]}."""
    model, text = config["director"]["critic"], {"type": "string"}
    small = cache / f"screening-{digest('screening', 1, file_hash(film))}.mp4"
    if not small.exists():
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", film, "-map", "0:v:0", "-map", "0:a:0", "-vf", "scale=854:-2", "-c:v", "libx264", "-crf", 26,
                 "-c:a", "aac", "-b:a", "128k", small])
    ask = ("Recording 1 is the finished cut. Picture 1 shows the comic pages." + (" Picture 2 shows the known characters with their ids." if faces else "")
           + f"\n\nShots:\n{table(shots)}")
    saved = cache / f"watch-{digest('watch', 1, WATCH, model, ask, small.name, analyze.picture_key(sheet))}.json"
    if not saved.exists():
        log("critic: watching the scene")
        one = {"type": "object", "properties": {"shot": text, "kind": {"enum": KINDS}, "what": text, "fix": text},
               "required": ["shot", "kind", "what", "fix"], "additionalProperties": False}
        question = analyze.user_message(ask, sheet, *([faces] if faces else []))
        question["content"].append({"type": "media", "path": str(small)})
        write_json(saved, analyze.ask_online(config, [{"role": "system", "content": WATCH}, question], {
            "type": "object", "properties": {"score": {"type": "integer"}, "summary": text, "problems": {"type": "array", "items": one, "maxItems": 12}},
            "required": ["score", "summary", "problems"], "additionalProperties": False}, model))
    return read_json(saved)


def hear(config: Config, files: list[Path], cache: Path) -> list[dict | None]:
    """What is in these recordings, told by somebody who does not know what they should be. Asked "is this a shout?" a model says yes."""
    model, text = config["director"]["critic"], {"type": "string"}
    keys = [cache / f"heard-{digest('heard', 2, HEAR, model, file_hash(f))}.json" for f in files]
    todo = [i for i, k in enumerate(keys) if not k.exists() and keys.index(k) == i]        # a cry is the same whichever way it was asked for

    def ask(group: list[int]) -> None:
        parts = [{"type": "text", "text": f"Describe these {len(group)} recordings, one by one, in order."}]
        for i in group:
            light = cache / f"light-{digest('light', 1, file_hash(files[i]))}.mp3"
            if not light.exists():
                run_cmd(["ffmpeg", "-y", "-v", "error", "-i", files[i], "-ac", 1, "-ar", 32000, "-b:a", "96k", light])
            parts.append({"type": "media", "path": str(light)})
        one = {"kind": {"enum": ["voice", "cry", "effect", "ambience", "music"]}, "what": text, "sex": {"enum": ["man", "woman", "girl", "boy", "none"]}, "age": text,
               "feeling": {"enum": FEELINGS}, "energy": {"type": "integer"}, "natural": {"type": "integer"}, "faults": text}
        n = len(group)
        try:
            log(f"critic: listening to {n} recordings")
            answer = analyze.ask_online(config, [{"role": "system", "content": HEAR}, {"role": "user", "content": parts}], {
                "type": "object", "properties": {"recordings": {"type": "array", "minItems": n, "maxItems": n, "items": {
                    "type": "object", "properties": one, "required": [*one], "additionalProperties": False}}}, "required": ["recordings"],
                "additionalProperties": False}, model)["recordings"]
        except ValueError as e:
            log(f"critic: nobody can listen ({e})")
            return
        for i, a in zip(group, answer):
            write_json(keys[i], a)

    analyze.together(ask, [todo[k:k + 8] for k in range(0, len(todo), 8)])
    return [read_json(k) if k.exists() else None for k in keys]


def listen(config: Config, wanted: list[tuple[Path, str]], cache: Path) -> list[dict]:
    """Effects and music against what was ordered -> [{"score", "note"}]. Without anybody who can hear, everything passes."""
    model, heard = config["director"]["model"], hear(config, [f for f, _ in wanted], cache)
    asks = [f"ordered: {what}. heard: {h['kind']}, {h['what']}; feeling {h['feeling']}, energy {h['energy']}/5, natural {h['natural']}/10; faults: {h['faults'] or 'none'}" if h else None
            for (_, what), h in zip(wanted, heard)]
    keys = [cache / f"fits-{digest('fits', 1, FITS, model, a)}.json" for a in asks]
    todo = [i for i, a in enumerate(asks) if a and not keys[i].exists()]
    if todo:
        one = {"type": "object", "properties": {"score": {"type": "integer"}, "note": {"type": "string"}}, "required": ["score", "note"], "additionalProperties": False}
        answer = analyze.ask_online(config, [{"role": "system", "content": FITS}, analyze.user_message("\n".join(f"{n}. {asks[i]}" for n, i in enumerate(todo, 1)))], {
            "type": "object", "properties": {"recordings": {"type": "array", "items": one, "minItems": len(todo), "maxItems": len(todo)}}, "required": ["recordings"],
            "additionalProperties": False})["recordings"]
        for i, a in zip(todo, answer):
            write_json(keys[i], a)
    return [read_json(k) if a else {"score": 10, "note": "not heard"} for k, a in zip(keys, asks)]


def judge_voice(heard: dict | None, line: dict, person: dict, raised: float | None) -> dict:
    """A blind description of a line against the part. raised: pitch compared with the same actor speaking calmly; nobody shouts at the
    pitch of a chat."""
    if not heard:
        return {"score": 10, "note": "not heard"}
    score, why, force = float(heard["natural"]), [f"natural {heard['natural']}"], line.get("intensity", 3)
    male, female = heard["sex"] in ("man", "boy"), heard["sex"] in ("woman", "girl")
    if person.get("gender") == "female" and male or person.get("gender") == "male" and female:
        score, why = min(score, 2), [*why, f"sounds like a {heard['sex']}"]
    if (gap := force - heard["energy"]) > 0:
        score, why = score - 1.5 * gap, [*why, f"energy {heard['energy']} for {force}"]
    if line["emotion"] not in ("neutral", "calm") and force >= 3 and heard["feeling"] in FLAT:
        score, why = score - 2, [*why, f"{heard['feeling']} instead of {line['emotion']}"]
    needed = {4: 1.3, 5: 1.5}.get(force)
    if needed and raised is not None and raised < needed:
        score, why = min(score, 5) - (1 if raised < needed - 0.2 else 0), [*why, f"pitch only {raised:.2f} times the calm voice"]
    if heard["faults"]:
        score, why = score - 1, [*why, heard["faults"]]
    return {"score": max(1, round(score)), "note": "; ".join(why)}


MOMENTS = """You synchronise the sound of an anime. For each silent recording you get the sounds that belong to it. Say for each at which second of the
recording the thing that makes this sound is seen: the frame of contact for a blow, a step or a fall, the first movement for a creak or a rustle.
-1 if it cannot be seen in the recording at all."""


def moments(config: Config, clips: list[tuple[Path, list[str]]], cache: Path) -> list[list[float]]:
    """Filmed shots and their single sounds -> when each is really seen. The animation seldom keeps to the planned second. Empty if nobody can watch."""
    model, out = config["director"]["critic"], []
    keys = [cache / f"moments-{digest('moments', 1, MOMENTS, model, clip.name, sounds)}.json" for clip, sounds in clips]
    todo = [i for i, k in enumerate(keys) if clips[i][1] and not k.exists()]

    def ask(group: list[int]) -> None:
        parts = []
        parts.append({"type": "text", "text": "\n".join(f"Recording {n}: " + "; ".join(f"{k}. {x}" for k, x in enumerate(clips[i][1], 1)) for n, i in enumerate(group, 1))})
        for i in group:
            small = cache / f"rushes-{clips[i][0].stem}.mp4"
            if not small.exists():
                run_cmd(["ffmpeg", "-y", "-v", "error", "-i", clips[i][0], "-an", "-vf", "scale=768:-2", "-c:v", "libx264", "-crf", 25, small])
            parts.append({"type": "media", "path": str(small)})
        n = len(group)
        try:
            log(f"critic: finding the moments of {sum(len(clips[i][1]) for i in group)} sounds")
            answer = analyze.ask_online(config, [{"role": "system", "content": MOMENTS}, {"role": "user", "content": parts}], {
                "type": "object", "properties": {"recordings": {"type": "array", "minItems": n, "maxItems": n, "items": {
                    "type": "object", "properties": {"seconds": {"type": "array", "items": {"type": "number"}}}, "required": ["seconds"], "additionalProperties": False}}},
                "required": ["recordings"], "additionalProperties": False}, model)["recordings"]
        except ValueError as e:
            log(f"critic: nobody can watch ({e})")
            return
        for i, a in zip(group, answer):
            write_json(keys[i], a["seconds"])

    analyze.together(ask, [todo[k:k + 6] for k in range(0, len(todo), 6)])
    return [read_json(k) if k.exists() else [] for k in keys]
