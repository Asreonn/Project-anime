"""Have the director read every panel and turn the chapter into a script."""
from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import difflib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import series
from .core import Config, NoQuota, PipelineError, digest, free_ram_gb, log, memory_gb, read_json, write_json

PROMPT_VERSION = 5

KINDS = ["story", "title_card", "blank"]
LINE_TYPES = ["dialogue", "thought", "narration", "sound_effect", "sign", "credit"]
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "afraid", "surprised", "tense", "embarrassed", "disgusted"]
PACES = ["very_slow", "slow", "normal", "fast", "very_fast"]
CAMERAS = ["static", "push_in", "pull_out", "tilt_down", "tilt_up", "pan_left", "pan_right"]
MOODS = ["mysterious", "calm", "epic", "tense", "comedic", "melancholic", "romantic", "action"]

SYSTEM = """You adapt a comic into a faithful motion-comic script. You see a few panels at a time, in reading
order, and answer for each of them under its id.
Describe only what is visible. Never invent events, names or dialogue.
description is about the drawing alone: never mention balloons, boxes, captions, lettering or what they say.
Transcribe the lettering in each numbered red box of a panel exactly, one line per box, joining words split across lines.
A page with only the series logo, credits or a chapter title is a title_card. A picture with nothing recognisable in
it, such as plain colour, a gradient or a few decorative strokes, is blank. Everything else is story.
Hand-drawn noises such as STEP, RUSTLE or HOOT are sound_effect. Rectangular story captions are narration.
If a red box holds no lettering at all, return empty text with type sign.
The balloon tail points at the speaker. If the speaker is not visible use the most likely known character, or "unknown".
Reuse the ids of known characters when the hair, face and clothes match; add a character only when clearly new.
Direct every spoken line like a voice director, from the drawing itself: the face, mouth, posture, the shape of the balloon
(spiky = shouted, thin or shaky = weak, cloud = thought), bold or small lettering, and the previous lines.
delivery: how this one line is said, in 3 to 12 words, naming what the face or body does and what the voice does. It must
fit this drawing only; two lines never share the same delivery.
pace: speed of speech. intensity: 1 whisper, 2 soft, 3 normal talk, 4 raised voice, 5 shout. Do not make everything 3.
motion_score: 3 = strong action or an important emotional change, 2 = clear body or element movement (walking, fire,
water, hair in wind), 1 = subtle life only, 0 = still object or lettering.
motion: one or two English sentences describing the small, physically plausible movement that continues this exact
picture for five seconds, without changing the composition.
ambience: the continuous background sound of the place, e.g. "quiet stone room, faint candle crackle"; never "none".
sounds: up to two short concrete sounds heard at this moment, e.g. "leather boots on a stone floor"; empty if none."""


def schema() -> dict:
    """What is asked about each panel of a group."""
    text = {"type": "string"}
    def obj(props: dict) -> dict:
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    line = obj({"box": {"type": "integer", "minimum": 1}, "text": text,
                "type": {"enum": LINE_TYPES}, "speaker": text, "emotion": {"enum": EMOTIONS},
                "delivery": text, "pace": {"enum": PACES}, "intensity": {"type": "integer", "minimum": 1, "maximum": 5}})
    person = obj({"id": text, "name": text, "gender": {"enum": ["male", "female", "unknown"]},
                  "age": {"enum": ["child", "young", "adult", "old", "unknown"]}, "look": text})
    return obj({
        "id": text, "kind": {"enum": KINDS}, "description": text,
        "characters": {"type": "array", "items": person, "maxItems": 4},
        "lines": {"type": "array", "items": line},
        "focus_x": {"type": "number", "minimum": 0, "maximum": 1},
        "focus_y": {"type": "number", "minimum": 0, "maximum": 1},
        "motion": text, "motion_score": {"type": "integer", "minimum": 0, "maximum": 3},
        "camera": {"enum": CAMERAS}, "mood": {"enum": MOODS},
        "ambience": text, "sounds": {"type": "array", "items": text, "maxItems": 2}})


def panel_view(strip: Image.Image, panel: dict, max_side: int = 1100) -> Image.Image:
    """The panel plus its own lettering, each region outlined and numbered."""
    x0, y0, x1, y1 = panel["box"]
    for t in panel["texts"]:
        b = t["bubble"] or t["box"]
        x0, y0, x1, y1 = min(x0, b[0]), min(y0, b[1]), max(x1, b[2]), max(y1, b[3])
    x0, y0, x1, y1 = max(0, x0 - 8), max(0, y0 - 8), min(strip.width, x1 + 8), min(strip.height, y1 + 8)
    view = strip.crop((x0, y0, x1, y1))
    draw, font = ImageDraw.Draw(view), ImageFont.load_default(26)
    for i, t in enumerate(panel["texts"], 1):
        bx0, by0, bx1, by1 = t["box"]
        box = [bx0 - x0 - 4, by0 - y0 - 4, bx1 - x0 + 4, by1 - y0 + 4]
        draw.rectangle(box, outline=(255, 0, 0), width=3)
        tag = [box[0], max(0, box[1] - 28)]
        draw.rectangle([*tag, tag[0] + 14 + 14 * len(str(i)), tag[1] + 28], fill=(255, 0, 0))
        draw.text((tag[0] + 6, tag[1]), str(i), fill="white", font=font)
    view.thumbnail((max_side, max_side), Image.LANCZOS)
    return view


def as_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def claude_message(messages: list[dict]) -> tuple[str, dict]:
    """Chat messages with data URLs -> system prompt and one user message in Anthropic's form."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    content = []
    for part in messages[-1]["content"]:
        if part["type"] == "text":
            content.append(part)
        else:
            head, data = part["image_url"]["url"].split(",", 1)
            content.append({"type": "image", "source": {"type": "base64", "media_type": head[5:].split(";")[0], "data": data}})
    return system, {"type": "user", "message": {"role": "user", "content": content}}


def ask_claude(model: str, messages: list[dict], response_schema: dict) -> dict:
    """One question to the `claude` command, which uses the user's own plan. It gets no tools, settings or project files."""
    system, message = claude_message(messages)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE") or k == "CLAUDE_CONFIG_DIR"}
    with tempfile.TemporaryDirectory() as empty:
        done = subprocess.run(["claude", "-p", "--model", model, "--input-format", "stream-json", "--output-format", "stream-json",
                               "--verbose", "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
                               "--system-prompt", system or "You look at comic panels precisely.", "--json-schema", json.dumps(response_schema)],
                              input=json.dumps(message) + "\n", capture_output=True, text=True, cwd=empty, env=env, timeout=600)
    for row in reversed(done.stdout.splitlines()):
        answer = json.loads(row) if row.startswith("{") else {}
        if answer.get("type") == "result":
            if answer.get("is_error") or not isinstance(answer.get("structured_output"), dict):
                raise ValueError(str(answer.get("result") or answer.get("subtype"))[:200])
            return answer["structured_output"]
    raise ValueError(f"claude stopped with {done.returncode}: {done.stderr[-200:]}")


def missing(answer: object, schema: dict, where: str = "answer") -> str | None:
    """What is wrong with an answer that no server has checked against its schema, or None."""
    kind = schema.get("type")
    fits = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float)}.get(kind)
    if fits and (not isinstance(answer, fits) or (kind in ("integer", "number") and isinstance(answer, bool))):
        return f"{where} must be of type {kind}"
    if "enum" in schema and answer not in schema["enum"]:
        return f"{where} must be one of {schema['enum']}"
    if kind == "object":
        for name in schema.get("required", []):
            if name not in answer:
                return f"{where}.{name} is missing"
        return next(filter(None, (missing(v, schema["properties"][k], f"{where}.{k}") for k, v in answer.items() if k in schema.get("properties", {}))), None)
    if kind == "array":
        if not schema.get("minItems", 0) <= len(answer) <= schema.get("maxItems", len(answer)):
            return f"{where} has {len(answer)} items"
        return next(filter(None, (missing(v, schema.get("items", {}), f"{where}[{i}]") for i, v in enumerate(answer))), None)
    return None


OPENCODE_AGENT = {"$schema": "https://opencode.ai/config.json", "default_agent": "director", "agents": {"director": {
    "description": "Answers one question about pictures", "mode": "primary", "permissions": [{"action": "*", "resource": "*", "effect": "deny"}]}}}


def ask_opencode(model: str, messages: list[dict], response_schema: dict) -> dict:
    """One question to any model OpenCode is signed in to, such as openrouter/meta/muse-ember-1.1. Every tool is denied."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    agent = json.loads(json.dumps(OPENCODE_AGENT))
    agent["agents"]["director"]["system"] = system or "You look at comic panels precisely."
    # Without a limit OpenRouter reserves credit for the longest possible reply and refuses on a small balance.
    provider, name = model.split("/", 1)
    agent["provider"] = {provider: {"models": {name: {"limit": {"context": 200_000, "output": 6000}}}}}
    texts, files = [], []
    with tempfile.TemporaryDirectory(prefix="anime-director-") as tmp:
        for part in messages[-1]["content"]:
            if part["type"] == "text":
                texts.append(part["text"])
            else:
                head, data = part["image_url"]["url"].split(",", 1)
                files.append(Path(tmp) / f"picture{len(files) + 1}.{head[11:].split(';')[0]}")
                files[-1].write_bytes(base64.b64decode(data))
        (Path(tmp) / "opencode.json").write_text(json.dumps(agent))
        question = "\n".join(texts) + ("\n\nReply with one JSON object and nothing else, no code fence. It must match this JSON schema:\n"
                                       + json.dumps(response_schema))
        done = subprocess.run(["opencode", "run", "--standalone", "--archived", "--agent", "director", "-m", model, "--format", "json",
                               *(x for f in files for x in ("-f", str(f))), "--", question], cwd=tmp, env={**os.environ, "PWD": tmp},
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    reply = []
    for row in done.stdout.splitlines():
        event = json.loads(row) if row.startswith("{") else {}
        if event.get("type") == "error":
            raise ValueError(str((event.get("error") or {}).get("message", event.get("error")))[:200])
        if event.get("type") == "text":
            reply.append(event["part"]["text"])
    if not reply:
        raise ValueError(f"opencode stopped with {done.returncode}: {done.stderr[-200:]}")
    answer = series.last_json("".join(reply))
    if problem := missing(answer, response_schema):
        raise ValueError(problem)
    return answer


ASKING = 3                      # questions to the online director at the same time, over all threads
_free, _asking = threading.Condition(), 0


@contextlib.contextmanager
def a_seat():
    """Wait for one of the ASKING seats. Every question is a program of 0.4 GB; with little memory left only one runs beside the film."""
    global _asking
    with _free:
        while _asking >= ASKING or _asking and (free_ram_gb() < 2.5 + 0.5 * _asking or memory_gb("SwapFree") < 0.3 * memory_gb("SwapTotal")):
            _free.wait(5)
        _asking += 1
    try:
        yield
    finally:
        with _free:
            _asking -= 1
            _free.notify_all()


def together(work, groups: list) -> list:
    """Independent questions side by side; the answers in order."""
    with concurrent.futures.ThreadPoolExecutor(ASKING) as pool:
        return list(pool.map(work, groups))


def ask_agy(model: str, messages: list[dict], response_schema: dict) -> dict:
    """One question to Google's Antigravity command, on the user's own plan: "agy/gemini-4-neon-high". It works read-only in an empty folder."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    with a_seat(), tempfile.TemporaryDirectory(prefix="anime-director-") as tmp:
        texts, pictures, recordings = [], [], []
        for part in messages[-1]["content"]:
            if part["type"] == "text":
                texts.append(part["text"])
            elif part["type"] == "media":
                recordings.append(f"recording{len(recordings) + 1}{Path(part['path']).suffix}")
                shutil.copyfile(part["path"], Path(tmp) / recordings[-1])
            else:
                head, data = part["image_url"]["url"].split(",", 1)
                pictures.append(f"picture{len(pictures) + 1}.{head[11:].split(';')[0]}")
                (Path(tmp) / pictures[-1]).write_bytes(base64.b64decode(data))
        (Path(tmp) / "schema.json").write_text(json.dumps(response_schema))
        shown = "\n".join([*(f"Picture {i}: @{f}" for i, f in enumerate(pictures, 1)), *(f"Recording {i}: @{f}" for i, f in enumerate(recordings, 1))])
        question = f"{system}\n\n{shown}\n\n" + "\n".join(texts) + "\n\nEverything you need is above. Look at the pictures, watch and listen to the recordings, use no other tools, and answer."
        if len(question.encode()) > 100_000:            # one argument may not be longer than 128 KB
            (Path(tmp) / "question.txt").write_text(question)
            question = f"Answer the question in @question.txt . Its pictures:\n{shown}"
        done = subprocess.run(["agy", "--model", model.split("/", 1)[1], "--sandbox", "--mode", "plan", "--disable-slash-commands", "--output-format", "json",
                               "--json-schema", "schema.json", f"-p={question}"], cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    try:
        reply = json.loads(done.stdout[done.stdout.index("{"):])
    except ValueError:
        raise ValueError(f"agy stopped with {done.returncode}: {(done.stderr or done.stdout)[-200:]}") from None
    if reply.get("status") != "SUCCESS" or not isinstance(reply.get("structured_output"), dict):
        raise ValueError(str(reply.get("error") or reply.get("response") or reply.get("status"))[:200])
    if problem := missing(reply["structured_output"], response_schema):
        raise ValueError(problem)
    return reply["structured_output"]


_empty: dict[str, float] = {}      # provider -> when its quota is said to be back


def _until(problem: str) -> float:
    """"Resets in 1h2m3s" -> that moment, at most ten minutes away, for it may come back sooner."""
    left = re.search(r"Resets in (?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", problem)
    seconds = sum(int(n or 0) * k for n, k in zip(left.groups(), (3600, 60, 1))) if left else 0
    return time.monotonic() + min(seconds, 600)


def ask_online(config: Config, messages: list[dict], response_schema: dict, model: str | None = None) -> dict:
    """The director's answer: the chosen model, twice if need be, then its backups. ValueError if nobody answers."""
    c, problem = config["director"], None
    media = any(p["type"] == "media" for p in messages[-1]["content"])
    for model in (model or c["model"], model or c["model"], *c["backups"]):
        ask = ask_agy if model.startswith("agy/") else ask_opencode if "/" in model else ask_claude
        if ask is not ask_agy and media:
            problem = problem or f"{model} cannot watch or listen here"
            continue
        if ask is ask_agy and time.monotonic() < _empty.get("agy", 0.0):
            problem = f"{model}: quota reached a moment ago"
            continue
        try:
            return ask(model, messages, response_schema)
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            problem = f"{model}: {e}"
            if ask is ask_agy and "quota" in problem.lower():
                _empty["agy"] = _until(problem)
    # Films need not wait for the critic: what he did not hear or watch is not kept as judged, and he can do it later.
    if c["wait_for_quota"] and not (media and not c.get("wait_for_critic", True)) and re.search(r"usage limit|limit reached|quota|rate.?limit|resource.?exhausted", str(problem), re.I):
        raise NoQuota(f"The director has no free questions left ({str(problem)[:160]})")
    raise ValueError(str(problem)[:300])


class Director:
    """Whoever reads, stages and judges: an online model named in config.toml. The panels leave this machine."""

    def __init__(self, config: Config, log_file: Path | None = None):
        self.config = config

    def __enter__(self) -> "Director":
        return self

    def __exit__(self, *exc) -> None:
        pass

    def ask(self, messages: list[dict], response_schema: dict) -> dict:
        try:
            return ask_online(self.config, messages, response_schema)
        except ValueError as e:
            raise PipelineError(f"The director gave no usable answer: {e}. Run the same command again, or name another model in [director]") from e

    def prepare(self, wanted: dict[Path, list[dict]], response_schema: dict) -> None:
        """Answer independent questions into their cache files, three at a time. ask() picks up what is left."""
        todo = {f: m for f, m in wanted.items() if not f.exists()}
        if len(todo) > 1:
            with concurrent.futures.ThreadPoolExecutor(3) as pool:
                jobs = {pool.submit(ask_online, self.config, m, response_schema): f for f, m in todo.items()}
                for job in concurrent.futures.as_completed(jobs):
                    if isinstance(job.exception(), NoQuota):
                        raise job.exception()
                    if not job.exception():
                        write_json(jobs[job], job.result())


def slug_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "unknown"


def tesseract(crop: Image.Image) -> str:
    if not shutil.which("tesseract"):
        return ""
    big = crop.convert("L").resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
    buf = io.BytesIO()
    big.save(buf, "PNG")
    out = subprocess.run(["tesseract", "-", "-", "--psm", "6", "-l", "eng"], input=buf.getvalue(), capture_output=True)
    return " ".join(out.stdout.decode(errors="replace").split())


def similarity(a: str, b: str) -> float:
    clean = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    return difflib.SequenceMatcher(None, clean(a), clean(b)).ratio()


def sentence_case(text: str, names: list[str]) -> str:
    """Comic lettering is all capitals, and models answer in any case: normalise it for speech and subtitles."""
    text = " ".join(text.split())
    if any(c.islower() for c in text) and any(c.isupper() for c in text):
        return text
    text = re.sub(r"(^\W*|(?:[!?]|(?<!\.)\.)[\"”']?\s+)([a-z])", lambda m: m[1] + m[2].upper(), text.lower())
    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\b(mr|mrs|ms|dr)\.", lambda m: m[0].capitalize(), text)
    for name in names:
        text = re.sub(rf"\b{re.escape(name)}\b", name, text, flags=re.I)
    return text


def without_lettering(description: str) -> str:
    """Drop sentences about balloons or text: H3 would draw them."""
    kept = [p for p in re.split(r"(?<=[.!?])\s+(?=[A-Z])", description)
            if not re.search(r"\b(balloons?|speech bubbles?|bubbles? (contain|with)|text|lettering|captions?|words?|saying|reads)\b", p, re.I)]
    return " ".join(kept)


def settle_kind(kind: str, panel: dict, lines: list[dict], title: str) -> str:
    """A drawn panel is a title card only if the series title is really on it; losing a story panel is worse."""
    if kind != "title_card" or panel.get("text_only"):
        return kind
    return kind if title and any(similarity(l["text"], title) > 0.7 for l in lines) else "story"


def user_message(text: str, *images: Image.Image) -> dict:
    return {"role": "user", "content": [*({"type": "image_url", "image_url": {"url": as_data_url(i)}} for i in images),
                                        {"type": "text", "text": text}]}


def picture_key(*images: Image.Image) -> str:
    return hashlib.sha256(b"".join(i.tobytes() for i in images)).hexdigest()


GROUP = 8       # panels per question


def read_group(reader: Director, model: str, group: list[dict], views: list[Image.Image], cast: dict[str, dict], recent: list[str], ambience: str,
               faces: Image.Image | None, cache: Path, which: str) -> dict[str, dict]:
    """The director's first reading of a few neighbouring panels: panel id -> answer."""
    known = "\n".join(f"- {c['id']}: {c['name']}, {c['gender']}, {c['age']}, {c['look']}"
                      + (f"; also called {', '.join(c['aliases'])}" if c.get("aliases") else "") for c in cast.values())
    asks = []
    for n, p in enumerate(group, 2 if faces else 1):
        boxes = "; ".join(f"box {i} is " + ("inside a balloon, so somebody says or thinks it" if t["bubble"] else "lettering without a balloon")
                          for i, t in enumerate(p["texts"], 1))
        asks.append(f"Picture {n} is panel {p['id']}. " + (f"Numbered boxes: {len(p['texts'])}; return one line for each: {boxes}." if boxes else "No lettering; no lines."))
    text = (("Picture 1 shows the known characters with their ids.\n" if faces else "") + f"Known characters:\n{known or '- none yet'}\n\nPrevious lines:\n"
            + ("\n".join(recent[-10:]) or "- none") + (f"\n\nPrevious ambience: {ambience} (repeat it word for word while the place does not change)" if ambience else "")
            + "\n\n" + "\n".join(asks) + "\nfocus_x and focus_y are the most important point of the picture as fractions.")
    shown = ([faces] if faces else []) + views
    hit = cache / f"read-{digest('read', PROMPT_VERSION, SYSTEM, model, text, picture_key(*shown))}.json"
    if not hit.exists():
        log(f"analyze: reading panels {which}")
        n = len(group)
        answer = reader.ask([{"role": "system", "content": SYSTEM}, user_message(text, *shown)], {
            "type": "object", "properties": {"panels": {"type": "array", "items": schema(), "minItems": n, "maxItems": n}}, "required": ["panels"], "additionalProperties": False})
        if lost := {p["id"] for p in group} - {p["id"] for p in answer["panels"]}:
            raise PipelineError(f"The director skipped {', '.join(sorted(lost))}. Run the same command again")
        write_json(hit, answer)
    return {p["id"]: p for p in read_json(hit)["panels"]}


def analyze(config: Config, strip_file: Path, panels: list[dict], cache: Path, log_file: Path, profile: dict, slug: str) -> dict:
    strip = Image.open(strip_file).convert("RGB")
    cast = series.cast(profile)
    recent: list[str] = []
    ambience, out = "", []
    faces = series.portrait_sheet(slug)
    threshold = config["analysis"]["ocr_agreement"]
    names = [w for c in profile["characters"] for n in [c["name"], *c.get("aliases", [])] for w in n.split() if w[0].isupper()]
    names = list(dict.fromkeys([*names, *profile.get("pronunciation", {})]))
    model = config["director"]["model"]
    with Director(config, log_file) as reader:
        for i, panel in enumerate(panels):
            if i % GROUP == 0:
                answers = read_group(reader, model, panels[i:i + GROUP], [panel_view(strip, p, 900) for p in panels[i:i + GROUP]], cast, recent, ambience,
                                     faces, cache, f"{i + 1}-{min(i + GROUP, len(panels))}/{len(panels)}")
            answer = answers[panel["id"]]
            for c in answer["characters"]:
                c["id"] = series.resolve(slug_id(c["id"]), cast)
                if c["id"] != "unknown":
                    cast.setdefault(c["id"], c)
            by_box = {l["box"]: l for l in answer["lines"]}
            lines = []
            for n, t in enumerate(panel["texts"], 1):
                got = by_box.get(n) or {"text": "", "type": "dialogue", "speaker": "unknown", "emotion": "neutral",
                                          "delivery": "", "pace": "normal", "intensity": 3}
                kind = "dialogue" if t["bubble"] and got["type"] in ("sign", "narration", "credit") else got["type"]
                small = (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]) < 0.006 * strip.width ** 2
                if small and len(re.sub(r"\W", "", got["text"])) == 1:
                    got["text"], kind = "", "sign"         # sweat drops and other doodles read as a letter
                if not t["bubble"] and kind == "dialogue" and got["speaker"] in ("unknown", "narrator"):
                    kind = "narration"
                agree = similarity(got["text"], check := tesseract(strip.crop(t["box"])))
                flagged = kind != "sound_effect" and agree < threshold
                lines.append({"id": t["id"], "text": sentence_case(got["text"], names), "type": kind,
                              "speaker": "narrator" if kind == "narration" else series.resolve(slug_id(got["speaker"]), cast),
                              **{k: got[k] for k in ("emotion", "delivery", "pace", "intensity")},
                              **({"review": f"check against the page; OCR read: {check!r}"} if flagged else {})})
            recent += [f"- {l['speaker']}: {l['text']}" for l in lines if l["type"] in ("dialogue", "thought", "narration")]
            if answer["ambience"].strip().lower() not in ("", "none", "silence", "n/a"):
                ambience = answer["ambience"]
            answer["description"] = without_lettering(answer["description"])
            answer["kind"] = settle_kind(answer["kind"], panel, lines, profile["title"])
            out.append({"id": panel["id"], **{k: answer[k] for k in (
                "kind", "description", "motion", "motion_score", "camera", "mood", "sounds", "focus_x", "focus_y")},
                "ambience": ambience, "characters": [c["id"] for c in answer["characters"]], "lines": lines})
        proofread(config, out, cast, profile, {p["id"]: panel_view(strip, p, 640) for p in panels}, faces, cache, log_file)
        a = config["voice"]
        if a["language"] != a["source_language"]:
            translate(reader, out, a["language"], cache)
    return {"characters": cast, "panels": out}


PROOF = """You prepare a comic chapter for voice actors and animators. A small model has transcribed it and often confused who speaks.
You get the panels in reading order, their lettering outlined and numbered, and its draft. Correct everything, line by line.
speaker: who really says or thinks the line. Follow the balloon tail, the story and the turns of the conversation: an answer never comes from
the one who asked, nobody addresses himself, and people out of frame speak too. A story told in captions over other pictures belongs to the
character who is remembering or thinking it if the scene shows that, otherwise to narrator. Use an id from the list. Somebody not on it gets a
short new id such as "townsman", described in new_people; "unknown" only if it cannot matter.
type: dialogue is said aloud, thought is heard only by the reader, narration is a caption by narrator, sound_effect is a drawn noise or
action word (Huff, Stomp, Glance, Smile, Nod) even inside a balloon, sign is lettering that belongs to the picture, credit is about the
publisher, the title or the makers. Scribbles that are no word, such as "Vu", are sound_effect.
text: exactly what is written, in normal capitalisation, with spelling and names as in the cast; join nothing and leave nothing out.
emotion, delivery, pace, intensity 1-5: how an actor should say it here, from the picture and the moment; delivery in a few words.
characters: ids of the people drawn in the panel, also from behind or in part.
description: one or two sentences on what the panel shows: who does what, where. No lettering."""


def proofread(config: Config, panels: list[dict], cast: dict[str, dict], profile: dict, views: dict[str, Image.Image], faces: Image.Image | None,
              cache: Path, log_file: Path) -> None:
    """The director goes over the whole script with the pictures beside it; voices and film depend on every speaker being right."""
    text, model = {"type": "string"}, config["director"]["model"]
    line = {"type": "object", "additionalProperties": False, "required": ["id", "speaker", "type", "text", "emotion", "delivery", "pace", "intensity"],
            "properties": {"id": text, "speaker": text, "type": {"enum": LINE_TYPES}, "text": text, "emotion": {"enum": EMOTIONS}, "delivery": text,
                           "pace": {"enum": PACES}, "intensity": {"type": "integer", "minimum": 1, "maximum": 5}}}
    person = {"type": "object", "additionalProperties": False, "required": ["id", "name", "gender", "age", "look"],
              "properties": {"id": text, "name": text, "gender": {"enum": ["male", "female", "unknown"]}, "age": {"enum": ["child", "young", "adult", "old"]}, "look": text}}
    before: list[str] = []
    told = {c["id"]: c for c in profile["characters"]}
    with Director(config, log_file) as reader:
        for start in range(0, len(panels), 8):
            group = panels[start:start + 8]
            who = "\n".join(f"- {c['id']}: {c['name']}, {c['gender']}, {c['age']}, {c['look']}. {told.get(c['id'], {}).get('role', '')}"
                            + (f" Also called {', '.join(c['aliases'])}." if c.get("aliases") else "") for c in cast.values())
            draft = "\n".join(f"Picture {n}, panel {p['id']}:" + ("".join(
                f"\n  box {k}, id {l['id']}: {l['speaker']} ({l['type']}, {l['emotion']}): {l['text']}" for k, l in enumerate(p["lines"], 1)) or "\n  no lettering")
                for n, p in enumerate(group, 2 if faces else 1))
            ask = (("Picture 1 shows known characters with their ids.\n" if faces else "") + f"Setting: {profile.get('setting', '')}\n\nCast:\n{who}\n\n"
                   "Said before these panels:\n" + ("\n".join(before[-12:]) or "nothing, the chapter begins here") + f"\n\nDraft:\n{draft}")
            shown = ([faces] if faces else []) + [views[p["id"]] for p in group]
            one = {"type": "object", "additionalProperties": False, "required": ["id", "characters", "description", "lines"],
                   "properties": {"id": text, "characters": {"type": "array", "items": text}, "description": text, "lines": {"type": "array", "items": line}}}
            saved = cache / f"proof-{digest('proof', 1, PROOF, model, ask, picture_key(*shown))}.json"
            if not saved.exists():
                log(f"analyze: proofreading {group[0]['id']}-{group[-1]['id']}")
                write_json(saved, reader.ask([{"role": "system", "content": PROOF}, user_message(ask, *shown)], {
                    "type": "object", "additionalProperties": False, "required": ["panels", "new_people"],
                    "properties": {"panels": {"type": "array", "items": one, "minItems": len(group), "maxItems": len(group)},
                                   "new_people": {"type": "array", "items": person}}}))
            answer = read_json(saved)
            for c in answer["new_people"]:
                c["id"] = series.resolve(slug_id(c["id"]), cast)
                if c["id"] not in ("unknown", "narrator"):
                    cast.setdefault(c["id"], c)
            checked = {p["id"]: p for p in answer["panels"]}
            for p in group:
                new = checked.get(p["id"], {})
                p["characters"] = [c for c in dict.fromkeys(series.resolve(slug_id(c), cast) for c in new.get("characters", p["characters"])) if c in cast]
                p["description"] = without_lettering(new.get("description", "")) or p["description"]
                fixed = {l["id"]: l for l in new.get("lines", [])}
                for l in p["lines"]:
                    if got := fixed.get(l["id"]):
                        l.update({k: got[k] for k in ("type", "text", "emotion", "delivery", "pace", "intensity")})
                        l["speaker"] = "narrator" if got["type"] == "narration" else series.resolve(slug_id(got["speaker"]), cast)
                        l.pop("review", None)
                before += [f"{l['speaker']} ({l['type']}): {l['text']}" for l in p["lines"] if l["type"] in ("dialogue", "thought", "narration")]


def addressed(text: str, person: dict) -> bool:
    """True if the line calls this person by name, so somebody else must be speaking."""
    short = {w for n in [person["name"], *person.get("aliases", [])] for w in (n, n.split()[-1], n.split()[0]) if len(w) > 2}
    title = r"(?:(?:mr|mrs|ms|dame|sir|master|lady|lord)\.?\s+)?"
    return any(re.search(rf"(?:^|,\s*){title}{re.escape(w)}\s*(?:[,?!.…]|$)", text, re.I) for w in short
               if w.lower().rstrip(".") not in ("mr", "mrs", "dame", "master", "the", "sir"))


def continue_sentences(lines: list[dict]) -> None:
    """A sentence broken by an ellipsis keeps its speaker: give nameless halves the name of the other half."""
    joined = lambda a, b: a["text"].rstrip("\"'”’ ").endswith("...") and (
        b["text"].startswith("...") or b["text"][:1].islower() or "unknown" in (a["speaker"], b["speaker"]))
    pairs = list(zip(lines, lines[1:]))
    for a, b in pairs:
        if b["speaker"] == "unknown" and a["speaker"] not in ("unknown", "narrator") and joined(a, b):
            b["speaker"] = a["speaker"]
    for a, b in reversed(pairs):
        if a["speaker"] == "unknown" and b["speaker"] not in ("unknown", "narrator") and joined(a, b):
            a["speaker"] = b["speaker"]
    for l in lines:
        if l["speaker"] == "unknown" and l["type"] == "narration":
            l["speaker"] = "narrator"
        if l["speaker"] != "unknown" and str(l.get("review", "")).startswith("nobody"):
            del l["review"]


def translate(reader: Director, panels: list[dict], language: str, cache: Path) -> None:
    """Add `spoken`, the line in the voice language, next to the untouched original."""
    lines = [l for p in panels for l in p["lines"] if l["text"] and l["type"] in ("dialogue", "thought", "narration")]
    for start in range(0, len(lines), 12):
        batch = lines[start:start + 12]
        body = "\n".join(f"{i}. [{l['speaker']}, {l['emotion']}] {l['text']}" for i, l in enumerate(batch, 1))
        hit = cache / f"tr-{digest('tr', language, body)}.json"
        if not hit.exists():
            n = len(batch)
            answer = reader.ask([
                {"role": "system", "content": f"Translate comic lines into natural spoken '{language}' (ISO code) for "
                 "voice actors. Keep names, tone and length close. Return only the translations, in order."},
                {"role": "user", "content": body}],
                {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"},
                 "minItems": n, "maxItems": n}}, "required": ["lines"], "additionalProperties": False})
            write_json(hit, answer)
        for l, t in zip(batch, read_json(hit)["lines"]):
            l["spoken"] = t


SUBTITLES = """You subtitle an animated series. Translate the dialogue of one scene into '{language}' (ISO code) the way native speakers
would really say it in that mood: idiomatic, short enough to read at a glance, never word for word. Keep who is polite, who is
rude, and names. Where the language has a familiar and a polite address (sen, siz), choose by how these two people stand to each other and stay with it.
Translate names of peoples, titles and legends the same way every time. Stay under the number of characters given for a line, or it cannot be read in time. Add nothing that is not said, no titles either. Return one translation per numbered line, in order."""


def subtitle_lines(config: Config, lines: list[dict], language: str, cache: Path, log_file: Path) -> list[str]:
    """The spoken lines in the subtitle language; whole scenes at once, so that answers fit their questions."""
    out: list[str] = []
    with Director(config, log_file) as reader:
        for start in range(0, len(lines), 40):
            batch = lines[start:start + 40]
            body = "\n".join(f"{i}. [{l['speaker']}, {l['type']}, {l.get('delivery') or l['emotion']}, at most {max(14, round(l.get('seconds', 4) * 18))} characters] {l['text']}" for i, l in enumerate(batch, 1))
            saved = cache / f"sub-{digest('sub', 2, SUBTITLES, language, config['director']['model'], body)}.json"
            if not saved.exists():
                n = len(batch)
                answer = reader.ask([{"role": "system", "content": SUBTITLES.format(language=language)}, user_message(body)],
                                    {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"},
                                     "minItems": n, "maxItems": n}}, "required": ["lines"], "additionalProperties": False})
                if len(answer["lines"]) != n:
                    raise PipelineError(f"Subtitles: {len(answer['lines'])} translations for {n} lines; run the command again")
                write_json(saved, answer)
            # Some models hand the number of the line back with it.
            out += [re.sub(rf"^{i}[.)]\s+", "", t) for i, t in enumerate(read_json(saved)["lines"], 1)]
    return out


HEADS = """Locate every head of a person in this comic panel, hair included. Skip people seen only from behind or too small to
have a face. Give each as bbox_2d [left, top, right, bottom], from 0 to 1000 across the picture. No heads: empty list."""


def heads(config: Config, strip_path: Path, panels: list[dict], cache: Path, log_file: Path) -> dict[str, list[list[float]]]:
    """Panel id -> heads as [left, top, right, bottom] fractions, so that a moving camera can keep them whole."""
    box = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000}, "minItems": 4, "maxItems": 4}
    wanted = {"type": "object", "properties": {"heads": {"type": "array", "items": box, "maxItems": 6}},
              "required": ["heads"], "additionalProperties": False}
    out = {}
    with Image.open(strip_path) as strip, Director(config, log_file) as reader:
        for p in panels:
            view = strip.crop(p["box"]).convert("RGB")
            view.thumbnail((1000, 1000), Image.LANCZOS)
            saved = cache / f"heads-{digest('heads', 1, HEADS, picture_key(view))}.json"
            if not saved.exists():
                write_json(saved, reader.ask([user_message(HEADS, view)], wanted))
            out[p["id"]] = [[v / 1000 for v in h] for h in read_json(saved)["heads"] if h[0] < h[2] and h[1] < h[3]]
    return out


MARKS = """This picture guides an animator, and everything that only exists in comics must be painted out of it. Locate each such
mark: drawn sound words and letters, scribbles and squiggles beside a person that show anger or surprise, sweat drops floating
beside a head, puffs of breath, short emphasis or motion strokes in the air, smell lines, arrows. Not people, clothes, hair,
folds, furniture, plants, signs on buildings or the frame. Box each one tightly as bbox_2d [left, top, right, bottom], from 0
to 1000 across the picture. None: empty list. Also box every person's head, hair included, as heads."""


def marks(config: Config, files: list[Path], cache: Path, log_file: Path) -> dict[Path, list[list[float]]]:
    """Comic marks (sound words, puffs, emphasis strokes) in each picture, as fractions. H3 copies them into the film."""
    box = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000}, "minItems": 4, "maxItems": 4}
    wanted = {"type": "object", "properties": {"heads": {"type": "array", "items": box, "maxItems": 6},
                                                "marks": {"type": "array", "items": box, "maxItems": 12}},
              "required": ["heads", "marks"], "additionalProperties": False}
    out = {}
    ask = {}
    for f in files:
        view = Image.open(f).convert("RGB")
        view.thumbnail((1000, 1000), Image.LANCZOS)
        ask[f] = (cache / f"marks-{digest('marks', 2, MARKS, config['director']['model'], picture_key(view))}.json",
                  [user_message(MARKS, view)])
    with Director(config, log_file) as reader:
        reader.prepare(dict(ask.values()), wanted)
        for f, (saved, question) in ask.items():
            if not saved.exists():
                write_json(saved, reader.ask(question, wanted))
            answer = read_json(saved)
            on_face = lambda m: any(h[0] < (m[0] + m[2]) / 2 < h[2] and h[1] < (m[1] + m[3]) / 2 < h[3] for h in answer["heads"])
            # A box this large holds a person or scenery, not a mark; one on a face would take the features with it.
            out[f] = [[v / 1000 for v in m] for m in answer["marks"]
                      if m[0] < m[2] and m[1] < m[3] and (m[2] - m[0]) * (m[3] - m[1]) < 80_000 and not on_face(m)]
    return out
