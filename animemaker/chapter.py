"""A whole chapter without anybody watching: it is split into scenes, several are staged while another is filmed, and the finished scenes are joined."""
from __future__ import annotations

import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from . import analyze, direct
from .core import Busy, Config, NoQuota, PipelineError, Run, log, playing, read_json, run_cmd, wait_until_free
from .pipeline import execute

STAGING = 3                     # scenes staged at the same time; the online director answers side by side, the graphics card cannot
SHORT, LONG = 7, 18             # panels of a part; much longer ones cannot be judged as one scene


def parts(scenes: list[dict], last: int) -> list[tuple[int, int]]:
    """Scenes of the story as stretches of panels. A short one goes on into the scene after it, or a memory would be a film of its own."""
    number = lambda pid: int(re.sub(r"\D", "", pid) or 0)
    starts = sorted({1, *(number(s["first"]) for s in scenes if 1 <= number(s["first"]) <= last)})
    spans = [(a, b - 1) for a, b in zip(starts, [*starts[1:], last + 1])]
    out: list[tuple[int, int]] = []
    for a, b in spans:
        before = out[-1][1] - out[-1][0] + 1 if out else SHORT
        if out and (before < SHORT or b == last and b - a + 1 < SHORT) and b - out[-1][0] + 1 <= LONG:
            out[-1] = out[-1][0], b
        else:
            out.append((a, b))
    return out


def patiently(config: Config, work, name: str):
    """Do it, and do it again after a game, a full memory or an empty quota. Any other fault gets two more chances."""
    faults = 0
    while True:
        try:
            return work()
        except NoQuota as e:
            log(f"{name}: {e}. Trying again in 20 minutes")
            time.sleep(20 * 60)
        except Busy as e:
            log(f"{name}: {str(e).split('. ')[0]}; waiting")
            wait_until_free(config) if playing(config) else time.sleep(20)
        except Exception as e:                      # one scene may not take the night down with it
            faults += 1
            log(f"{name}: {type(e).__name__}: {str(e)[:300]}")
            if faults == 3:
                (config.path("workspace") / f"{name.replace(' ', '-')}.error.txt").write_text(traceback.format_exc())
                return None
            time.sleep(15)


def produce(config: Config, title: str, number: int, source: Path) -> Path:
    whole = Run(config, title, number)
    patiently(config, lambda: execute(whole, source, "voice"), "voices")
    found = read_json(whole.chapter / "panels.json")
    script = read_json(whole.dir / "script.json")
    with Image.open(whole.chapter / "strip.png") as strip, analyze.Director(config) as reader:
        notes = patiently(config, lambda: direct.treatment(reader, config["director"]["model"], strip, script, found, whole.cache), "notes")
    if not notes:
        raise PipelineError("The director could not read the chapter")
    stretch = parts(notes["scenes"], len(found))
    log(f"chapter: {len(stretch)} parts: " + ", ".join(f"{a}-{b}" for a, b in stretch))
    runs = [Run(config, title, number, p) for p in stretch]
    ready, made = [threading.Event() for _ in runs], {}

    def stage() -> None:
        name = lambda run: "staging {}-{}".format(*run.selection)
        with ThreadPoolExecutor(STAGING) as pool:
            boards = [pool.submit(patiently, config, lambda run=run: execute(run, source, "storyboard"), name(run)) for run in runs]
            # Cleaning pictures needs memory, so that part stays one after another, in the order of the story.
            for run, board, done in zip(runs, boards, ready):
                try:
                    board.result()
                    patiently(config, lambda: execute(run, source, "guides"), name(run))
                finally:
                    done.set()              # filming tries again itself, and reports what is wrong

    threading.Thread(target=stage, daemon=True).start()
    for n, (run, done) in enumerate(zip(runs, ready), 1):
        a, b = run.selection
        done.wait()
        log(f"chapter: filming part {n} of {len(runs)}, panels {a}-{b}")
        if film := patiently(config, lambda: execute(run, source), f"filming {a}-{b}"):
            made[run.selection] = film
        else:
            log(f"chapter: panels {a}-{b} could not be made; going on without them")
    if not made:
        raise PipelineError("No part of the chapter could be made")
    return join(config, whole, [made[p] for p in stretch if p in made])


def join(config: Config, run: Run, films: list[Path]) -> Path:
    """One film out of the parts. Their sound overlaps a little, so that music does not stop at every seam."""
    first = config["subtitles"]["languages"][0] if config["subtitles"]["burn"] else None
    takes = [f for film in films if (f := film.with_suffix(f".{first}.mp4") if first else film).exists()] or films
    out = run.dir / f"{run.title}-ch{run.number:02d}{'.' + first if first else ''}.mp4"
    chain, inputs, clock = [], [], 0.0
    for n, f in enumerate(takes):
        inputs += ["-i", f]
        length = float(run_cmd(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]).stdout)
        chain.append(f"[{n}:v:0]fps={config['video']['fps']},setsar=1,format=yuv420p[v{n}]")
        chain.append(f"[{n}:a:0]aresample=48000,afade=t=in:d=0.12,afade=t=out:st={max(0.0, length - 0.35):.3f}:d=0.35,adelay={round(clock * 1000)}:all=1[a{n}]")
        clock += length
    k = len(takes)
    chain.append("".join(f"[v{n}]" for n in range(k)) + f"concat=n={k}:v=1[v]")
    chain.append("".join(f"[a{n}]" for n in range(k)) + f"amix=inputs={k}:normalize=0:duration=longest[a]")
    tmp = out.with_suffix(".tmp.mp4")
    run_cmd(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(chain), "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "fast",
             "-crf", 17, "-c:a", "aac", "-b:a", "224k", "-movflags", "+faststart", tmp])
    tmp.replace(out)
    log(f"chapter: {out} ({clock:.0f} s from {k} parts)")
    return out
