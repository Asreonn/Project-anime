"""Mux the master, write subtitles and record what was made."""
from __future__ import annotations

import json
from pathlib import Path

from . import analyze
from .core import Config, PipelineError, Run, file_hash, log, run_cmd, write_json


def stamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


STYLE = "Fontname=Noto Sans,Bold=1,Fontsize=17,PrimaryColour=&H00FFFFFF,OutlineColour=&H00101010,Outline=1.6,Shadow=0,MarginV=22"
CODES = {"tr": "tur", "en": "eng", "de": "deu", "fr": "fra", "es": "spa", "ja": "jpn", "ko": "kor"}


def subtitles(shots: dict, texts: list[str] | None = None) -> str:
    """SRT with the spoken lines, or with `texts` in their place."""
    out, i = [], 0
    for s in shots["shots"]:
        for l in s["lines"]:
            i += 1
            a = s["start_frame"] / shots["fps"] + l["at"]
            out.append(f"{i}\n{stamp(a)} --> {stamp(a + l['seconds'] + 0.15)}\n{spoken(l, texts[i - 1] if texts else l['text'])}\n")
    return "\n".join(out)


def spoken(line: dict, text: str) -> str:
    """Thoughts and narration in italics, as subtitles do."""
    return f"<i>{text}</i>" if line.get("type") in ("thought", "narration") else text


def probe(video: Path) -> dict:
    return json.loads(run_cmd(["ffprobe", "-v", "error", "-count_packets", "-show_entries",
                               "stream=codec_type,width,height,nb_read_packets,duration", "-of", "json", video]).stdout)


def export(config: Config, run: Run, shots: dict, picture: Path, mix: Path, out: Path) -> Path:
    spoken_in, tracks = config["voice"]["language"], {}
    lines = [l for s in shots["shots"] for l in s["lines"]]
    for language in dict.fromkeys([*config["subtitles"]["languages"], spoken_in]) if lines else ():
        texts = None if language == spoken_in else analyze.subtitle_lines(config, lines, language, run.cache, run.dir / "director.log")
        tracks[language] = out.with_suffix(f".{language}.srt")
        tracks[language].write_text(subtitles(shots, texts), encoding="utf-8")
    tmp = out.with_suffix(".tmp.mp4")
    # Players can switch these subtitles on and off; the first language is on by default.
    inputs = [x for f in tracks.values() for x in ("-i", f)]
    maps = [x for i in range(len(tracks)) for x in ("-map", f"{i + 2}:s")]
    names = [x for i, k in enumerate(tracks) for x in (f"-metadata:s:s:{i}", f"language={CODES.get(k, k)}", f"-disposition:s:{i}", "0" if i else "default")]
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", picture, "-i", mix, *inputs, "-map", "0:v", "-map", "1:a", *maps, "-c:v", "copy",
             "-c:a", "aac", "-b:a", "256k", "-c:s", "mov_text", *names, "-movflags", "+faststart", tmp])
    streams = {s["codec_type"]: s for s in probe(tmp)["streams"]}
    video, sound = streams["video"], streams["audio"]
    wanted = shots["frames"] / shots["fps"]
    if int(video["nb_read_packets"]) != shots["frames"]:
        raise PipelineError(f"Export has {video['nb_read_packets']} frames, expected {shots['frames']}")
    if abs(float(sound["duration"]) - wanted) > 0.1:
        raise PipelineError(f"Sound lasts {sound['duration']}s, picture {wanted:.2f}s")
    tmp.replace(out)
    if config["subtitles"]["burn"] and tracks:
        # A second copy with the subtitles drawn into the picture, for phones and sites that ignore subtitle tracks.
        first = next(iter(tracks))
        burned = out.with_suffix(f".{first}.mp4")
        plain = run.dir / "burn.srt"        # the filter's own syntax trips over special characters in a path
        plain.write_text(tracks[first].read_text(encoding="utf-8"), encoding="utf-8")
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", out.resolve(), "-map", "0:v", "-map", "0:a", "-vf", f"subtitles=burn.srt:force_style='{STYLE}'",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
                 burned.resolve()], cwd=run.dir)
        plain.unlink()
        log(f"export: {burned} (subtitles: {first})")
    write_json(out.with_suffix(".manifest.json"), {
        "title": run.title, "chapter": run.number, "selection": run.selection, "seconds": round(wanted, 2),
        "size": [video["width"], video["height"]], "sha256": file_hash(out), "config": config.data,
        "shots": [{k: s.get(k) for k in ("id", "panel", "mode", "start_frame", "frames")} for s in shots["shots"]]})
    log(f"export: {out} ({wanted:.1f}s)")
    return out
