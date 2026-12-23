"""Turn the script and the measured voices into a locked shot list."""
from __future__ import annotations

from . import series
from .core import Config, log
from .render import travel_seconds, is_inset
from .voice import SPOKEN, acting

SCENERY, REACTION = 3.2, 2.2     # shortest shot, in seconds, without and with characters
READ_SFX = 0.4


def snap_frames(seconds: float, fps: int, top: int) -> int:
    """H3 accepts 17k+5 frames; its trained range starts at 124."""
    want = max(124, int(seconds * fps + 0.999))
    return min(top, want + (5 - want % 17) % 17)


LANGUAGES = {"en": "English", "tr": "Turkish", "ko": "Korean", "ja": "Japanese", "zh": "Chinese", "es": "Spanish",
             "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese", "ru": "Russian", "ar": "Arabic"}


def h3_prompt(panel: dict, cast: dict[str, dict], lines: list[dict], profile: dict, language: str) -> str:
    """MiniMax H3 image-to-video prompt: anchor line, then the three documented fields.

    `lines` are the spoken lines the lips should follow; without any, every mouth stays closed.
    """
    looks = "; ".join(cast[c]["look"].rstrip(".") for c in panel["characters"] if c in cast)
    camera = {"push_in": "The camera pushes in with small amplitude at slow speed toward the main subject and comes to rest.",
              "pull_out": "The camera pulls out with small amplitude at slow speed and comes to rest."}.get(
              panel["camera"], "The camera holds a static shot.")
    said, ids = [], {}
    for l in lines:
        first = l["speaker"] not in ids
        tag = ids.setdefault(l["speaker"], f"S{len(ids) + 1}")
        voice = series.voice_of(profile, l["speaker"]) or {}
        who = voice.get("description") if first else None
        look = cast.get(l["speaker"], {}).get("look")
        who = f"{who or 'the speaker'}" + (f", shown with {look.rstrip('.')}," if first and look else "")
        words = f"<d>[{LANGUAGES.get(language, 'English')}] {l['text']}</d>"
        if l["type"] == "dialogue" and l["speaker"] in panel["characters"]:
            said.append(f"At {l['at']:.1f} seconds {who} ({tag}), {acting(l)}, says: {words}")
        else:
            said.append(f"At {l['at']:.1f} seconds {who} ({tag}) says in an off-screen voiceover: {words} "
                        "while the lips of everyone on screen remain completely closed.")
    if not said and panel["characters"]:
        said = ["Every character keeps their lips closed."]
    sounds = ", ".join(panel["sounds"]) or panel["ambience"] or "quiet room tone"
    return (
        "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
        "integrated_multimodal_description: [Shot 1] 2D-animated, clean manhwa line art with flat cel shading, "
        f"exactly matching the reference picture. {panel['description'].rstrip('.')}. "
        + (f"Characters: {looks}. " if looks else "")
        + f"{panel['motion'].rstrip('.')}. {' '.join(said)} {camera} "
        "Faces, hair, clothing, colours, line work and background stay unchanged for the whole shot. "
        "No text, letters or speech balloons appear.\n\n"
        f"overall_soundscape: {sounds}.\n\nnon_diegetic_music: N/A")


def join_text_only(story: list[dict], geometry: dict[str, dict]) -> list[dict]:
    """Lines on an empty page have no picture: speak them over the next one, or the last if none follows."""
    out, waiting = [], []
    for p in story:
        if geometry[p["id"]].get("text_only"):
            waiting += p["lines"]
        else:
            out.append({**p, "lines": waiting + p["lines"]})
            waiting = []
    if waiting and out:
        out[-1]["lines"] = out[-1]["lines"] + waiting
    return out


def plan(config: Config, script: dict, panels: list[dict], voices: dict, page_width: int, profile: dict,
         faces: dict[str, list] | None = None) -> dict:
    fps, v, a = config["video"]["fps"], config["voice"], config["animate"]
    geometry = {p["id"]: p for p in panels}
    story = join_text_only([p for p in script["panels"] if p["kind"] == "story"], geometry)
    ranked = sorted((p for p in story if p["motion_score"] >= a["min_motion"]),
                    key=lambda p: -p["motion_score"])      # stable: earlier panels win ties
    animated = {p["id"] for p in ranked[:a["max_shots"]]} if a["enabled"] else set()
    shots, clock = [], 0                                     # the clock counts frames, so nothing drifts
    for p in story:
        g = geometry[p["id"]]
        t, lines = v["lead_in"], []
        for l in p["lines"]:
            if l["id"] in voices:
                sec = voices[l["id"]]["seconds"]
                lines.append({"id": l["id"], "speaker": l["speaker"], "type": l["type"], "emotion": l["emotion"],
                              **{k: l[k] for k in ("delivery", "pace", "intensity") if k in l},
                              "text": l.get("spoken") or l["text"], "at": round(t, 3), "seconds": sec,
                              "wav": voices[l["id"]]["wav"]})
                t += sec + v["line_gap"]
        w, h = g["box"][2] - g["box"][0], g["box"][3] - g["box"][1]
        base = SCENERY if not p["characters"] else REACTION
        if not is_inset(w, h, page_width):
            base = max(base, travel_seconds(w, h))
        silent = sum(l["type"] not in SPOKEN or l["id"] not in voices for l in p["lines"])
        seconds = max(base + READ_SFX * silent, t + 0.25 if lines else 0)
        mode = "animate" if p["id"] in animated else "camera"
        if mode == "animate":
            seconds = max(seconds, 4.0)
        frames = round(seconds * fps)
        shot = {"id": p["id"].replace("p", "s"), "panel": p["id"], "mode": mode, "camera": p["camera"],
                "focus": [p["focus_x"], p["focus_y"]], "faces": (faces or {}).get(p["id"], []), "start_frame": clock, "frames": frames, "lines": lines,
                "fade_in": not shots or g["gap_before"] > 0.9 * page_width, "mood": p["mood"],
                "ambience": p["ambience"], "sounds": p["sounds"]}
        if mode == "animate":
            speech = a["speech"] if lines else "off"
            shot["speech"] = speech
            shot["prompt"] = h3_prompt(p, script["characters"], lines if speech != "off" else [], profile, v["language"])
            shot["render_frames"] = snap_frames(seconds, 24, a["max_frames"])
        shots.append(shot)
        clock += frames
    log(f"plan: {len(shots)} shots, {clock / fps:.1f}s, {len(animated)} with full motion")
    return {"fps": fps, "frames": clock, "shots": shots}
