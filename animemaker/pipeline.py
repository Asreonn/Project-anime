"""Stage order. Each stage reads the previous artifact and can be rerun on its own."""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import analyze, audio, casting, critic, direct, export, panels, plan, plates, render, report, series, voice
from .core import Config, PipelineError, Run, digest, file_hash, free_vram_gb, log, read_json, run_worker, write_json
from .ingest import ingest

STAGES = ["ingest", "detect", "panels", "pictures", "script", "voice", "storyboard", "plan", "guides", "render", "sound", "export"]


def vision(config: Config, task: str, work: Path, **job) -> dict:
    python = config.path("comfy") / ".venv" / "bin" / "python"
    device = "cuda" if free_vram_gb() > 2.5 else "cpu"
    if device == "cpu":
        log(f"{task}: GPU is busy, using the CPU")
    return run_worker(python, "vision", {"task": task, "device": device, **job}, work)


def panel_pictures(config: Config, run: Run, found: list[dict], wanted: list[dict],
                   keep: frozenset[str] = frozenset()) -> dict[str, dict]:
    """Clean, enlarge and depth-map the chosen panels. Lettering in `keep` is part of the drawing."""
    strip = cv2.imread(str(run.chapter / "strip.png"))
    clean, cache = config["panels"]["clean_text"], run.cache
    page_width, items = strip.shape[1], []
    lettering = [t for p in found for t in p["texts"]]
    folder = run.chapter / "panels"
    folder.mkdir(exist_ok=True)
    for p in wanted:
        x0, y0, x1, y1 = p["box"]
        crop = strip[y0:y1, x0:x1]
        mask = panels.erase_mask(strip, p["box"], [t for t in lettering if t["id"] not in keep]) if clean else np.zeros(crop.shape[:2], np.uint8)
        src, msk = folder / f"{p['id']}.png", folder / f"{p['id']}.mask.png"
        cv2.imwrite(str(src), crop)
        cv2.imwrite(str(msk), mask)
        key = digest("picture", 1, file_hash(src), file_hash(msk))
        items.append({"id": p["id"], "source": src, "mask": msk, "clean": cache / f"clean-{key}.png",
                      "large": cache / f"large-{key}.png", "depth": cache / f"depth-{key}.png",
                      "inset": render.is_inset(x1 - x0, y1 - y0, page_width)})
    todo = lambda k: [i for i in items if not i[k].exists()]
    if work := todo("clean"):
        log(f"pictures: removing lettering from {len(work)} panels")
        vision(config, "inpaint", folder, model=str(config.model("vision/lama_large_512px.ckpt")),
               items=[{"image": str(i["source"]), "mask": str(i["mask"]), "out": str(i["clean"])} for i in work])
    if work := todo("large"):
        log(f"pictures: enlarging {len(work)} panels")
        vision(config, "upscale", folder, model=str(config.model("upscale_models/realesr-animevideov3.pth")),
               items=[{"image": str(i["clean"]), "out": str(i["large"])} for i in work])
    if work := todo("depth"):
        log(f"pictures: estimating depth for {len(work)} panels")
        config.model("vision/depth-anything-v2-small-hf/model.safetensors")
        vision(config, "depth", folder, model=str(config.model("vision/depth-anything-v2-small-hf")),
               items=[{"image": str(i["clean"]), "out": str(i["depth"])} for i in work])
    return {i["id"]: {"image": str(i["large"]), "depth": str(i["depth"]), "clean": str(i["clean"]),
                      "source": str(i["source"]), "inset": i["inset"]} for i in items}


def mark_mask(picture: np.ndarray, boxes: list[list[float]]) -> np.ndarray:
    """Cover each boxed mark, following strokes that stick out of its box as long as they stay about that small."""
    h, w = picture.shape[:2]
    pad = max(3, round(min(h, w) * 0.012))
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    strokes = (cv2.absdiff(grey, cv2.medianBlur(grey, 31)) > 45).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    mask = np.zeros((h, w), np.uint8)
    for left, top, right, bottom in boxes:
        x0, y0, x1, y1 = (max(0, int(left * w) - pad), max(0, int(top * h) - pad), int(right * w) + pad, int(bottom * h) + pad)
        mask[y0:y1, x0:x1] = 255
        for i in np.unique(labels[y0:y1, x0:x1]):
            if i and max(stats[i, 2], stats[i, 3]) <= 2 * max(x1 - x0, y1 - y0):
                mask[labels == i] = 255
    return cv2.dilate(mask, np.ones((pad, pad), np.uint8))


def references(config: Config, run: Run, shots: dict, media: dict[str, dict], log_file: Path) -> dict[Path, Path]:
    """Guide picture -> the same picture without comic marks, which H3 would otherwise animate as part of the scene.

    A picture placed by hand in guides/ (p019.png, or a character id) is used as it is.
    """
    names = {f: r.get("who") or r["panel"] for s in shots["shots"] for f, r in zip(render.guides(s, media), s.get("pictures", [])) if "sign" not in r and "design" not in r}
    by_hand = {f: run.dir / "guides" / f"{name}.png" for f, name in names.items()}
    out = {f: g for f, g in by_hand.items() if g.exists()}
    folder, current = run.dir / "references", {f: f for f in sorted(names) if f not in out}
    folder.mkdir(parents=True, exist_ok=True)
    for _ in range(2):          # the reader rarely finds every mark at once
        if not current:
            break
        found, items, after = analyze.marks(config, sorted(set(current.values())), run.cache, log_file), [], {}
        for f, now in current.items():
            if not found[now]:
                continue
            picture = cv2.imread(str(now))
            source, stencil = folder / f"{names[f]}.png", folder / f"{names[f]}.mask.png"
            cv2.imwrite(str(source), picture)
            cv2.imwrite(str(stencil), mark_mask(picture, found[now]))
            after[f] = out[f] = run.cache / f"guide-{digest('guide', 2, file_hash(source), file_hash(stencil))}.png"
            if not out[f].exists():
                items.append({"image": str(source), "mask": str(stencil), "out": str(out[f])})
        if items:
            log(f"pictures: removing comic marks from {len(items)} guide pictures")
            vision(config, "inpaint", folder, model=str(config.model("vision/lama_large_512px.ckpt")), items=items)
        current = after
    return out


def execute(run: Run, source: Path, until: str = "export", screening: int = 0) -> Path:
    config, chapter, last = run.config, run.chapter, STAGES.index(until)
    chapter.mkdir(parents=True, exist_ok=True)
    logs = chapter / "logs"
    log(f"{run.title}, chapter {run.number}" + (f", panels {run.selection[0]}-{run.selection[1]}" if run.selection else ""))

    meta = run.stage("ingest", chapter / "source.json", [source], lambda: ingest(source, run.number, chapter))
    if last < 1:
        return chapter / "source.json"

    detector = "vision/comic-text-and-bubble-detector"
    regions = run.stage("detect", chapter / "regions.json", [meta["strip_sha256"], detector, 0.35], lambda: vision(
        config, "detect", chapter, model=str(config.model(detector)), images=[str(chapter / "strip.png")],
        threshold=0.35)["regions"][0])
    if last < 2:
        return chapter / "regions.json"

    ps = config["panels"]
    found = run.stage("panels", chapter / "panels.json", [regions, meta["strip_sha256"], ps["min_area"], ps["max_aspect"], 3],
                      lambda: panels.build(cv2.imread(str(chapter / "strip.png")), regions, ps["min_area"], ps["max_aspect"]))
    sheets = report.overview(chapter / "strip.png", found, chapter / "panels.jpg")
    if not found:
        raise PipelineError("No panels were found")
    lo, hi = run.selection or (1, len(found))
    chosen = found[lo - 1:hi]
    if not chosen:
        raise PipelineError(f"This chapter has {len(found)} panels; the selection {lo}-{hi} is empty")
    log(f"panels: {len(found)} found, {len(chosen)} selected; overview in {sheets[0]}")
    if last < 3:
        return sheets[0]

    pictures = panel_pictures(config, run, found, chosen)
    if last < 4:
        return chapter / "panels"

    v, profile = config["voice"], series.load(run.title)
    whole = chapter / "full" / "script.json"
    if run.selection and whole.exists() and not (run.dir / "script.json").exists():
        # The whole chapter has been read and proofread already; reading a part again could only differ from it.
        inside, everything = {p["id"] for p in chosen}, read_json(whole)
        run.dir.mkdir(parents=True, exist_ok=True)
        write_json(run.dir / "script.json", {**everything, "panels": [p for p in everything["panels"] if p["id"] in inside]})
    script = run.stage("script", run.dir / "script.json",
                       [chosen, meta["strip_sha256"], analyze.PROMPT_VERSION, analyze.SYSTEM, v["language"], v["source_language"],
                        config["analysis"]["ocr_agreement"], series.cast(profile),
                        sorted((f.name, file_hash(f)) for f in series.portrait_dir(run.title).glob("*.png"))],
                       lambda: analyze.analyze(config, chapter / "strip.png", chosen, run.cache, logs / "director.log", profile, run.title))
    check_script(script, run.dir / "script.json")
    # Only the reader can tell a shop sign from speech, so panels with signs are painted a second time.
    bare = {t["id"] for p in chosen for t in p["texts"] if not t["bubble"]}
    signs = frozenset(l["id"] for p in script["panels"] for l in p["lines"]
                      if l["type"] == "sign" and l["text"].strip() and l["id"] in bare)
    if signs:
        pictures = panel_pictures(config, run, found, chosen, signs)
    report.review(run.dir / "review.html", run, chosen, pictures, script, None)
    flagged = sum("review" in l for p in script["panels"] for l in p["lines"])
    if flagged:
        log(f"script: {flagged} lines need a look; open {run.dir / 'review.html'} and edit script.json")
    if last < 5:
        return run.dir / "review.html"

    back = run.dir / "sent-back.json"         # what the critic wants to hear again: {"voice": {line: times}, "music": times}
    sent = read_json(back) if back.exists() else {}
    voices = voice.synthesize(config, script, run.cache, run.dir, run.title, profile, sent.get("voice"))
    profile = series.load(run.title)          # a part may have been given to somebody else
    if last < 6:
        return run.dir

    film = config["animate"]["enabled"] and config["animate"]["style"] == "film"
    if film:
        board = run.stage("storyboard", run.dir / "storyboard.json",
                          [script, chosen, {k: v["seconds"] for k, v in voices.items()}, direct.VERSION, direct.SYSTEM, direct.TREATMENT, direct.WARDROBE, direct.CHECK],
                          lambda: direct.storyboard(config, chapter / "strip.png", script, chosen, voices, run.cache, logs / "director.log", found,
                                                    # A selection is staged knowing how the story goes on, if the chapter has been read.
                                                    read_json(whole) if whole.exists() else None))
        if last < 7:
            return run.dir / "storyboard.json"
        faces = sorted((f.name, file_hash(f)) for f in series.portrait_dir(run.title).glob("*.png"))
        shots = run.stage("plan", run.dir / "shots.json", [script, board, voices, config["animate"], config["video"], v, profile, faces, "film", 2],
                          lambda: direct.plan(config, script, board, voices, profile, run.title))
        away = sorted(({r["panel"] for s in shots["shots"] for r in s.get("pictures", []) if "panel" in r} | {d["panel"] for d in shots.get("designs", []) if d["panel"]}) - set(pictures))
        if away:        # a place may be shown best by a panel outside the selection
            pictures |= panel_pictures(config, run, found, [p for p in found if p["id"] in away], signs)
    else:
        if last < 7:
            return run.dir
        # Only a camera that travels can cut a head off.
        peopled = {p["id"] for p in script["panels"] if p["kind"] == "story" and p["characters"]}
        travelling = [p for p in chosen if p["id"] in peopled and render.travels(*render.extent(p["box"]), meta["width"])]
        faces = analyze.heads(config, chapter / "strip.png", travelling, run.cache, logs / "director.log") if travelling else {}
        shots = run.stage("plan", run.dir / "shots.json", [script, chosen, voices, config["animate"], config["video"], v, profile, faces, 2],
                          lambda: plan.plan(config, script, chosen, voices, meta["width"], profile, faces))
    if not shots["shots"]:
        raise PipelineError("The selection contains no story panels")
    report.review(run.dir / "review.html", run, chosen, pictures, script, shots)
    if last < 8:
        return run.dir / "shots.json"

    media = {k: {"image": Path(p["image"]), "depth": Path(p["depth"]), "clean": Path(p["clean"]), "inset": p["inset"]} for k, p in pictures.items()}
    guides = None
    if film:
        guides = references(config, run, shots, media, logs / "director.log")
        if last < 9:            # everything up to here is reading and cleaning; from here on the video model draws
            return run.dir / "references"
        if config["animate"]["plates"]:
            plates.designs(config, run, shots, media, logs / "comfy-plates.log")
            guides = plates.prepare(config, run, shots, board, script["characters"], media, guides, logs / "comfy-plates.log")
    parts, spoken = render.render_shots(config, shots, media, run.cache, run.dir, logs / "comfy-video.log", guides)
    render.concat(parts, run.dir / "picture.mp4")
    if last < 10:
        return run.dir / "picture.mp4"

    if film:                    # put every blow and step where it is seen, not where it was planned
        single = [[i for i, last in enumerate(s.get("sounds_last", [])) if not last and s["sounds_at"][i] >= 0] if s["mode"] == "film" else [] for s in shots["shots"]]
        seen = critic.moments(config, [(part, [s["sounds"][i] for i in which]) for s, part, which in zip(shots["shots"], parts, single)], run.cache)
        shots = {**shots, "shots": [dict(s) for s in shots["shots"]]}
        for s, which, at in zip(shots["shots"], single, seen):
            if len(at) == len(which):
                found = dict(zip(which, at))
                s["sounds_at"] = [t if (t := found.get(i, -1)) >= 0 and t < s["frames"] / shots["fps"] else planned for i, planned in enumerate(s["sounds_at"])]
    cries = {}
    for s in shots["shots"]:
        for kind, who in filter(None, s.get("sounds_human", [])):
            if actor := voice.actor_of(config, run.title, profile, who):
                folder = config.path("voices") / run.title / "actors" / actor.replace(":", "-")
                casting.fetch(actor, folder)
                cries[kind, who] = folder / f"{kind}.wav"
    mix = audio.build(config, shots, run.cache, run.dir, logs / "comfy-audio.log", spoken, cries, sent.get("music", 0))
    if last < 11:
        return mix
    name = f"{run.title}-ch{run.number:02d}" + (f"-p{lo:03d}-{hi:03d}" if run.selection else "")
    cut = export.export(config, run, shots, run.dir / "picture.mp4", mix, run.dir / f"{name}.mp4")
    rounds = config["animate"].get("screenings", 0)
    if not film or not rounds:
        return cut
    return screened(run, source, cut, shots, board, script, chosen, chapter, sent, back, screening, rounds)


def screened(run: Run, source: Path, film: Path, shots: dict, board: dict, script: dict, chosen: list[dict], chapter: Path, sent: dict, back: Path,
             screening: int, rounds: int) -> Path:
    """Show the finished cut to the critic. A weak scene is staged, spoken or scored anew where he says so, and the best cut is kept."""
    with Image.open(chapter / "strip.png") as strip:
        sheet = critic.pages(strip, chosen, run.cache)
    try:
        verdict = critic.watch(run.config, film, shots, sheet, series.portrait_sheet(run.title), run.cache)
    except ValueError as e:
        log(f"critic: nobody can watch ({e})")
        return film
    log(f"critic: {verdict['score']}/10. {verdict['summary']}")
    for p in verdict["problems"]:
        log(f"  {p['shot']} {p['kind']}: {p['what']}")
    kept, record = run.dir / "screenings", run.dir / "screenings" / "scores.json"
    kept.mkdir(exist_ok=True)
    scores = read_json(record) if record.exists() and screening else []
    for f in run.dir.glob(f"{film.stem}*.*"):
        shutil.copyfile(f, kept / f"{screening}-{f.name}")
    scores.append({"score": verdict["score"], "problems": verdict["problems"]})
    write_json(record, scores)
    if verdict["score"] < critic.PASS and screening < rounds:
        lines = {s["id"]: [l["id"] for l in s["lines"]] for s in shots["shots"]}
        for p in verdict["problems"]:
            if p["kind"] == "voice":
                for lid in lines.get(p["shot"], []):
                    sent.setdefault("voice", {})[lid] = screening + 1
            elif p["kind"] == "music":
                sent["music"] = screening + 1
        write_json(back, sent)
        write_json(run.dir / "storyboard.json", direct.restage(run.config, board, verdict, script, sheet, run.cache))
        return execute(run, source, screening=screening + 1)
    best = max(range(len(scores)), key=lambda i: (scores[i]["score"], i))
    if best != screening:
        log(f"critic: cut {best + 1} was better ({scores[best]['score']}/10); keeping it")
        for f in kept.glob(f"{best}-*"):
            shutil.copyfile(f, run.dir / f.name.split("-", 1)[1])
    return film


def check_script(script: dict, file: Path) -> None:
    """script.json is meant to be edited by hand, so say precisely what is wrong with it."""
    problems = [f"{c}: a character needs name, gender, age and look" for c, d in script["characters"].items()
                if not {"name", "gender", "age", "look"} <= set(d)]
    for p in script["panels"]:
        for field, allowed in (("kind", analyze.KINDS), ("camera", analyze.CAMERAS), ("mood", analyze.MOODS)):
            if p[field] not in allowed:
                problems.append(f"{p['id']}.{field} is {p[field]!r}; use one of {', '.join(allowed)}")
        for l in p["lines"]:
            if l["type"] not in analyze.LINE_TYPES:
                problems.append(f"{l['id']}.type is {l['type']!r}; use one of {', '.join(analyze.LINE_TYPES)}")
    if problems:
        raise PipelineError(f"{file} has invalid values:\n  - " + "\n  - ".join(problems))
