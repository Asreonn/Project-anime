"""Reference pictures made for filming: a calm portrait of each actor and an empty view of each place.

Comic panels make poor references. H3 opens a shot in whatever pose a portrait has, and brings along everybody it sees in a
picture of the place. So H3 first draws both anew, and the director checks them; a picture that fails is not used.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from . import analyze, render
from .comfy import Comfy, film_graph, upload
from .core import Config, Run, digest, file_hash, log, read_json, write_json

FRAMES, CHOSEN = 39, 24         # the shortest clip that has settled, and the frame that is kept
STYLE = ("The target video is high-quality 2D animation with clean line art and flat cel shading, in the art style of the reference "
         "picture.\n")
SILENCE = "\n\noverall_soundscape:\nsilence.\n\nnon_diegetic_music:\nN/A"

POSED = """This portrait tells an animator what a person looks like. Is it unsuitable because of a pose or face that would leak into every
shot: a raised or pointing arm, a hand near the face, crossed arms, a shout, closed eyes, or a turned-away head? A calm face with
a slight smile and arms down or out of view is suitable."""
CHECK = """The first picture is the original, the second was redrawn from it as a reference for animators. {task}
Accept the second picture only if all of that is true and it has no letters, stray marks or drawing errors."""
ACTOR = "It must show the same person, alone: same face, age, hair, eye colour and clothes, upright, calm, arms down."
PLACE = "It must show the same place in the same style and colours, completely empty: no person or animal, not even a part of " \
        "one. It must be evenly lit right into every corner, without black shading, bars or borders."


def actor_prompt(look: str) -> str:
    return (f"subject_definitions:\n<Subject 1> is the person in <Picture 1>: {look.rstrip('.')}.\n\n"
            "summary:\n[image reference] A character model sheet shot of <Subject 1> for a television anime.\n\n"
            "retention_analysis:\n<Subject 1> (appears in [Shot 1]): fully_preserved - the same face, hair, eye colour and clothes as in "
            "<Picture 1>; not the pose and not the expression.\n\ndetailed_description:\n" + STYLE +
            "[Shot 1] Medium shot from the waist up, straight on at eye level, in clear even daylight. <Subject 1> stands upright and relaxed, "
            "facing the camera, both arms hanging down at the sides, mouth closed, eyes open and looking at the viewer, with a calm neutral "
            "expression. The background is plain light grey and empty. <Subject 1> only blinks and breathes. Static camera." + SILENCE)


def place_prompt(look: str) -> str:
    return (f"subject_definitions:\n<Picture 1> shows the location: {look.rstrip('.')}.\n\n"
            "summary:\n[image reference] An empty background shot of this location for a television anime.\n\n"
            "retention_analysis:\n<Picture 1>: reference - the location, its architecture, furniture, materials, colours and light; not its framing.\n\n"
            "detailed_description:\n" + STYLE +
            f"[Shot 1] Wide establishing shot at eye level: {look.rstrip('.')}. The whole place is fully painted to every edge of the picture, "
            "deserted and still, evenly lit right into the corners. Static camera." + SILENCE)


DESIGNED = """The first picture is a model sheet for the animators, drawn from this description: {looks}
Accept it only if it shows exactly one such person: right sex and age, hair colour and length, every named garment in its colour and nothing that
contradicts the description, upright, calm, arms down, face to the viewer with both eyes, nose and mouth (hidden only if the description
says so), decently dressed in opaque cloth, plain background, no letters, no drawing errors. The picture may end anywhere below the knees; do not
object to feet or boots being cut off, or to the exact height of boots."""


def design_prompt(looks: str, pictures: list[str]) -> str:
    """pictures: "face" for a portrait whose clothes may be wrong, "panel" for a drawing of the scene."""
    say = {"face": "shows the face and hair of <Subject 1>; not necessarily the clothes", "panel": "is a drawing from the story in which <Subject 1> appears"}
    keep = {"face": "reference - the same face; not the pose, not the clothes unless they agree with the description",
            "panel": "reference - drawing style, clothes and hair of this person; not the pose, not the framing, not the light and nobody else"}
    return (f"subject_definitions:\n<Subject 1> is: {looks.rstrip('.')}.\n" + "\n".join(f"<Picture {n}> {say[p]}." for n, p in enumerate(pictures, 1))
            + "\n\nsummary:\n[image reference] A character model sheet shot of <Subject 1> for a television anime.\n\nretention_analysis:\n"
            + "\n".join(f"<Picture {n}>: {keep[p]}." for n, p in enumerate(pictures, 1)) + "\n\ndetailed_description:\n" + STYLE
            + f"[Shot 1] Full figure down to the knees, straight on at eye level, in clear even daylight. Exactly one person: <Subject 1>, {looks.rstrip('.')}. "
              "<Subject 1> stands upright and relaxed, facing the camera, both arms hanging down at the sides, mouth closed, with a calm neutral expression. All cloth is thick and opaque, falls loosely and shows nothing of the body beneath. The background is "
              "plain light grey and empty. <Subject 1> only breathes. Static camera." + SILENCE)


def designs(config: Config, run: Run, shots: dict, media: dict[str, dict], log_file: Path) -> None:
    """Draw everybody the way a scene shows them, once, before filming. Whoever is only described comes out different in every shot."""
    a = config["animate"]
    todo = [d for d in shots.get("designs", []) if not Path(d["file"]).exists()]
    with Comfy(config, log_file) as comfy:
        for d in todo:
            by_hand = run.dir / "guides" / f"{d['who']}.plate.png"
            Path(d["file"]).parent.mkdir(parents=True, exist_ok=True)
            if by_hand.exists():
                shutil.copyfile(by_hand, d["file"])
                continue
            known = [("face", Path(d["portrait"]))] if d["portrait"] else []
            shown = [("panel", Path(media[d["panel"]]["clean"]))] if d["panel"] in media else []
            tries, last = [known + shown, known or shown, shown or known], None
            for n, refs in enumerate(tries):
                prompt, seed = design_prompt(d["looks"], [k for k, _ in refs]), a["seed"] + 101 * n
                out = run.cache / f"plate-{digest('design', 1, prompt, [file_hash(f) for _, f in refs], a['width'], a['height'], a['film_steps'], seed)}.png"
                if not out.exists():
                    log(f"plates: drawing {d['who']}: {d['looks'][:90]}")
                    tools = {k: a[k] for k in ("film_model", "film_lora", "film_vae", "film_encoder") if a.get(k)}
                    frames = sorted(f for f in comfy.run(film_graph(prompt, a["width"], a["height"], FRAMES, a["film_steps"], seed,
                                                                    [upload(f, f"{file_hash(f)[:16]}{f.suffix}") for _, f in refs], **tools)) if f.suffix == ".png")
                    shutil.move(frames[min(CHOSEN, len(frames) - 1)], out)
                    for f in frames:
                        f.unlink(missing_ok=True)
                last = out
                if yes(config, DESIGNED.format(looks=d["looks"]), [out], run.cache) is not False:
                    break
            else:
                log(f"plates: {d['who']} was not accepted; using {'the portrait' if known else 'the last attempt'}")
                last = known[0][1] if known else last
            shutil.copyfile(last, d["file"])


def yes(config: Config, question: str, pictures: list[Path], cache: Path) -> bool | None:
    """The director's verdict, or None when nobody is there to give one."""
    model = config["director"]["model"]
    saved = cache / f"verdict-{digest('verdict', 1, model, question, [file_hash(p) for p in pictures])}.json"
    if not saved.exists():
        views = []
        for p in pictures:
            view = Image.open(p).convert("RGB")
            view.thumbnail((900, 900), Image.LANCZOS)
            views.append(view)
        schema = {"type": "object", "properties": {"reason": {"type": "string"}, "answer": {"type": "boolean"}},
                  "required": ["reason", "answer"], "additionalProperties": False}
        try:
            write_json(saved, analyze.ask_online(config, [analyze.user_message(question + "\nanswer: true or false.", *views)], schema))
        except ValueError as e:
            log(f"plates: no verdict ({e})")
            return None
    return read_json(saved)["answer"]


def without_shade(picture: Image.Image) -> Image.Image:
    """Cut off the black gradients comics lay over the edge of a panel; at most a fifth on each side."""
    grey = np.asarray(picture.convert("L"), np.float32)
    h, w = grey.shape
    middle, box = float(np.median(grey)), [0, 0, w, h]
    for _ in range(60):
        l, t, r, b = box
        cw, ch = max(4, (r - l) // 8), max(2, h // 60)
        top = min(grey[t:t + ch, l:l + cw].mean(), grey[t:t + ch, r - cw:r].mean())
        low = grey[b - ch:b, l:r].mean(1).min()             # below, only a frame line: floors and furniture are dark by nature
        if top < 0.75 * middle and t < h // 5:
            box[1] += ch
        elif low < 0.3 * middle and h - b < h // 5:
            box[3] -= ch
        else:
            break
    return picture.crop(box)


def redraw(comfy: Comfy, config: Config, name: str, prompt: str, source: Path, task: str, cache: Path) -> Path:
    """The redrawn picture, or the original if two attempts fail the check."""
    a = config["animate"]
    for seed in (a["seed"], a["seed"] + 101):
        out = cache / f"plate-{digest('plate', 1, prompt, file_hash(source), a['width'], a['height'], a['film_steps'], seed)}.png"
        if not out.exists():
            log(f"plates: drawing {name}")
            frames = sorted(f for f in comfy.run(film_graph(prompt, a["width"], a["height"], FRAMES, a["film_steps"], seed,
                                                            [upload(source, f"{file_hash(source)[:16]}{source.suffix}")])) if f.suffix == ".png")
            shutil.move(frames[min(CHOSEN, len(frames) - 1)], out)
            for f in frames:
                f.unlink(missing_ok=True)
        verdict = yes(config, CHECK.format(task=task), [source, out], cache)
        if verdict:
            return out
        if verdict is None:
            break               # nobody can judge another attempt either
    log(f"plates: {name} did not pass; using the original picture")
    return source


def prepare(config: Config, run: Run, shots: dict, board: dict, cast: dict[str, dict], media: dict[str, dict], tidy: dict[Path, Path],
            log_file: Path) -> dict[Path, Path]:
    """`tidy` maps each guide picture to its cleaned version; returns it with redrawn pictures where they are better."""
    out, wanted = dict(tidy), {}
    places = {p["panel"]: (k, p["look"]) for k, p in board["places"].items() if p.get("panel")}
    for s in shots["shots"]:
        for file, p in zip(render.guides(s, media), s.get("pictures", [])):
            if p.get("design") or p.get("painting") or "sign" in p:
                continue
            if "who" in p:
                wanted[file] = (p["who"], actor_prompt(cast[p["who"]]["look"]), ACTOR)
            elif p.get("panel") in places and not p.get("prop") and s["mode"] == "film":
                name, look = places[p["panel"]]
                wanted[file] = (name, place_prompt(look), PLACE)
    with Comfy(config, log_file) as comfy:
        for file, (name, prompt, task) in wanted.items():
            source = out.get(file, file)
            by_hand = run.dir / "guides" / f"{name}.plate.png"
            if by_hand.exists():
                out[file] = by_hand
            elif task is ACTOR and not yes(config, POSED, [source], run.cache):
                continue
            else:
                if task is PLACE:
                    lit = without_shade(Image.open(source).convert("RGB"))
                    source = run.cache / f"lit-{digest('lit', 1, file_hash(source), lit.size)}.png"
                    lit.save(source)
                out[file] = redraw(comfy, config, name, prompt, source, task, run.cache)
    return out
