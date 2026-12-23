"""Command line entry point."""
from __future__ import annotations

import argparse
import fcntl
import re
import signal
import sys
import time
from pathlib import Path

from . import casting, series, voice
from . import chapter as whole_chapter
from .core import ROOT, Busy, Config, NoQuota, PipelineError, Run, fail, log, read_json, wait_until_free
from .doctor import doctor
from .ingest import identify, list_chapters, slug
from .pipeline import STAGES, execute, panel_pictures


def selection(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", text)
    if not m or int(m[1]) < 1 or int(m[2] or m[1]) < int(m[1]):
        raise argparse.ArgumentTypeError("use a panel number or a range such as 1-6")
    return int(m[1]), int(m[2] or m[1])


def pick_source(config: Config, given: Path | None) -> Path:
    if given:
        if not given.exists():
            raise PipelineError(f"No such file: {given}")
        return given.resolve()
    found = sorted(p for p in (config.file.parent / "inputs").glob("*") if p.suffix.lower() in {".cbz", ".zip", ".pdf"})
    if len(found) != 1:
        raise PipelineError(f"inputs/ holds {len(found)} comics; name one with --source")
    return found[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anime", description="Turn a manhwa chapter into a voiced video, locally.")
    ap.add_argument("--config", type=Path, help="alternative config.toml")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="make a video; finished work is reused")
    r.add_argument("chapter", type=int)
    r.add_argument("--source", type=Path, help="CBZ, PDF or image folder (default: the only one in inputs/)")
    r.add_argument("--panels", type=selection, metavar="A-B", help="only these panels")
    r.add_argument("--pilot", action="store_true", help="short trial: panels 1-4 with one H3 shot")
    r.add_argument("--until", choices=STAGES, default="export", help="stop after this stage")
    r.add_argument("--redo", choices=["ingest", "detect", "panels", "script", "storyboard", "plan"], action="append", default=[],
                   help="rebuild this JSON even if it is current or hand-edited")
    r.add_argument("--style", choices=["film", "panels"], help="new filmed shots, or the drawn panels themselves (see config.toml)")
    r.add_argument("--no-h3", action="store_true", help="camera moves only: minutes instead of hours")
    r.add_argument("--no-wait", action="store_true", help="stop, instead of waiting, while a game or another program needs the GPU")
    w = sub.add_parser("chapter", help="make a whole chapter without supervision, scene by scene; run it again to continue")
    w.add_argument("chapter", type=int)
    w.add_argument("--source", type=Path)
    s = sub.add_parser("list", help="list the chapters of a comic")
    s.add_argument("--source", type=Path)
    r.add_argument("--speech", choices=["synced", "h3", "off"], help="who speaks in animated shots (see config.toml)")
    r.add_argument("--voice", choices=["chatterbox", "h3"], help="who reads the lines (see config.toml)")
    q = sub.add_parser("research", help="draft the series profile: characters, manner of speaking, voices")
    q.add_argument("--source", type=Path)
    q.add_argument("--title", help="title to look up (default: the file name)")
    q.add_argument("--hint", default="", help="anything that identifies the comic, e.g. author or official page")
    q.add_argument("--model", help="OpenCode model (default: config.toml)")
    q.add_argument("--force", action="store_true", help="replace an existing profile, keeping a backup")
    t = sub.add_parser("portrait", help="show the reader what a character looks like, cut from a panel")
    t.add_argument("character")
    t.add_argument("chapter", type=int)
    t.add_argument("panel", type=int)
    t.add_argument("--crop", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="fractions of the panel")
    t.add_argument("--source", type=Path)
    w = sub.add_parser("voices", help="design one original voice per character with H3")
    w.add_argument("--source", type=Path)
    w.add_argument("--only", nargs="+", default=[], metavar="ID")
    w.add_argument("--redo", action="store_true", help="make a new take even if a voice exists")
    a = sub.add_parser("cast", help="give a character the voice of a real person (EARS dataset, non-commercial)")
    a.add_argument("character")
    a.add_argument("actor", help="ears:p001 to ears:p107")
    a.add_argument("--source", type=Path)
    d = sub.add_parser("doctor", help="check programs, models and memory")
    d.add_argument("--graphs", action="store_true", help="also start ComfyUI on the CPU and validate every graph")
    args = ap.parse_args(argv)
    # A plain kill must also stop the model servers, exactly like Ctrl+C.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        config = Config(args.config)
        if args.command == "doctor":
            return 0 if doctor(config, args.graphs) else 1
        source = pick_source(config, args.source)
        if args.command == "list":
            for number, pages in list_chapters(source).items():
                print(f"chapter {number}: {len(pages)} pages")
            return 0
        name = slug(identify(source)[0])
        if args.command == "research":
            log(f"Ready: {series.research(config, name, args.title or identify(source)[0], args.hint, args.model, args.force)}")
            return 0
        if args.command == "portrait":
            chapter = Run(config, name, args.chapter).chapter
            if not (chapter / "panels.json").exists():
                raise PipelineError(f"Split the chapter first: ./anime run {args.chapter} --until panels")
            found = {p["id"]: p for p in read_json(chapter / "panels.json")}
            if f"p{args.panel:03d}" not in found:
                raise PipelineError(f"This chapter has panels 1-{len(found)}")
            # Cut from the cleaned, enlarged picture: H3 copies whatever lettering a reference still carries.
            wanted = found[f"p{args.panel:03d}"]
            clean = panel_pictures(config, Run(config, name, args.chapter), list(found.values()), [wanted])[wanted["id"]]["image"]
            log(f"Ready: {series.save_portrait(name, args.character, Path(clean), args.crop)}")
            return 0
        if args.command == "cast":
            casting.fetch(args.actor, config.path("voices") / name / "actors" / args.actor.replace(":", "-"))
            series.set_actor(name, args.character, args.actor)
            log(f"{args.character} is now {args.actor}. {casting.CREDIT}")
            return 0
        if args.command == "voices":
            made = voice.design(config, name, series.load(name), args.only, args.redo, ROOT / "runtime/voices.log")
            log(f"{len(made)} new voices. Listen to them in {config.path('voices') / name / 'designed'}")
            return 0
        if args.command == "chapter":
            workspace = config.path("workspace")
            workspace.mkdir(parents=True, exist_ok=True)
            with (workspace / ".lock").open("w") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise PipelineError("Another run is active in this workspace") from None
                log(f"Ready: {whole_chapter.produce(config, name, args.chapter, source)}")
            return 0
        if args.voice:
            config["voice"]["engine"] = args.voice
        if args.speech:
            config["animate"]["speech"] = args.speech
        if args.style:
            config["animate"]["style"] = args.style
        if args.no_h3:
            config["animate"]["enabled"] = False
        panels = args.panels
        if args.pilot:
            panels = panels or (1, 4)
            config["animate"].update(max_shots=1, min_motion=1)     # always show one H3 shot
        workspace = config.path("workspace")
        workspace.mkdir(parents=True, exist_ok=True)
        with (workspace / ".lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise PipelineError("Another run is active in this workspace") from None
            redo = frozenset(args.redo)
            while True:
                try:
                    result = execute(Run(config, name, args.chapter, panels, redo), source, args.until)
                    break
                except Busy as e:
                    if args.no_wait:
                        raise
                    log(f"{str(e).split('. ')[0]}. Waiting; the work continues by itself")
                    if isinstance(e, NoQuota):
                        time.sleep(20 * 60)
                    wait_until_free(config)
                    redo = frozenset()          # already rebuilt, or about to be
        log(f"Ready: {result}")
        return 0
    except PipelineError as e:
        fail(str(e))
        return 1
    except KeyboardInterrupt:
        fail("Stopped. Run the same command to continue.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
