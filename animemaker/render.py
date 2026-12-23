"""Pictures to moving shots: framing, camera moves, depth parallax and H3 clips."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from . import audio
from .comfy import FILM_TOOLS, Comfy, film_graph, h3_graph, upload
from .core import Config, PipelineError, digest, file_hash, free_vram_gb, log, run_cmd, run_worker

RENDER_VERSION = 1
SPEED = 0.25      # fastest travel, in frame heights (or widths) per second


def load(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise PipelineError(f"Cannot read {path}")
    return img


def travel_seconds(width: int, height: int, aspect: float = 16 / 9) -> float:
    """Time a tall or very wide picture needs to be shown completely."""
    extra = height * aspect / width - 1 if width / height < aspect else width / (height * aspect) - 1
    return min(7.0, 1.2 + extra / SPEED) if extra > 0.15 else 0.0


def is_inset(width: int, height: int, page_width: int) -> bool:
    return width < 0.5 * page_width and width / height < 16 / 9


def extent(box: list[int]) -> tuple[int, int]:
    return box[2] - box[0], box[3] - box[1]


def travels(width: int, height: int, page_width: int) -> bool:
    return not is_inset(width, height, page_width) and travel_seconds(width, height) > 0


def mount(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Place a small upright panel whole on a dimmed, blurred copy of itself."""
    h, w = img.shape[:2]
    s = max(width / w, height / h)
    back = cv2.resize(img, (max(width, round(w * s)), max(height, round(h * s))), interpolation=cv2.INTER_LINEAR)
    y, x = (back.shape[0] - height) // 2, (back.shape[1] - width) // 2
    back = cv2.GaussianBlur(back[y:y + height, x:x + width], (0, 0), width / 38)
    back = (back * 0.45).astype(np.uint8)
    s = min(width * 0.94 / w, height * 0.94 / h)
    fw, fh = round(w * s), round(h * s)
    front = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y, x = (height - fh) // 2, (width - fw) // 2
    back[y:y + fh, x:x + fw] = front
    return back


def around_faces(a: float, b: float, view: float, spans: list[tuple[float, float]]) -> tuple[float, float]:
    """Move the start and end of a travel so that faces stay whole.

    Faces that fit into one view stay in it throughout; otherwise the move runs from the first to the last one.
    """
    if not spans:
        return a, b
    first, last = min(spans), max(spans, key=lambda s: s[1])
    hold = lambda c, lo, hi: float(np.clip(c, hi - view / 2, lo + view / 2)) if hi - lo <= view else (lo + hi) / 2
    if last[1] - first[0] <= view:
        return hold(a, first[0], last[1]), hold(b, first[0], last[1])
    start, end = (first, last) if a <= b else (last, first)
    return hold(a, *start), hold(b, *end)


def path(w: int, h: int, camera: str, focus: list[float], seconds: float, aspect: float,
         faces: list[list[float]] | tuple = ()) -> tuple[np.ndarray, np.ndarray]:
    """Start and end windows as (centre x, centre y, width); every window stays inside the picture.

    `faces` are [left, top, right, bottom] as fractions of the picture.
    """
    full = min(w, h * aspect)
    fx, fy = float(np.clip(focus[0], 0, 1)) * w, float(np.clip(focus[1], 0, 1)) * h
    room_x, room_y = w - full, h - full / aspect
    zoom_a, zoom_b = {"push_in": (1.0, 0.9), "pull_out": (0.9, 1.0)}.get(camera, (1.0, 0.965))
    ax, ay, bx, by = fx, fy, fx, fy
    reach = SPEED * seconds
    if room_y > 0.15 * full / aspect:            # tall: travel vertically, down unless told otherwise
        d = min(room_y, reach * full / aspect) / 2
        mid = float(np.clip(fy, full / aspect / 2 + d, h - full / aspect / 2 - d))
        ay, by = (mid + d, mid - d) if camera == "tilt_up" else (mid - d, mid + d)
        ay, by = around_faces(ay, by, full / aspect, [(f[1] * h, f[3] * h) for f in faces])
        zoom_a = zoom_b = 1.0
    elif room_x > 0.15 * full:                   # wide: travel horizontally
        d = min(room_x, reach * full) / 2
        mid = float(np.clip(fx, full / 2 + d, w - full / 2 - d))
        ax, bx = (mid + d, mid - d) if camera == "pan_left" else (mid - d, mid + d)
        ax, bx = around_faces(ax, bx, full, [(f[0] * w, f[2] * w) for f in faces])
        zoom_a = zoom_b = 1.0
    def fit(cx: float, cy: float, z: float) -> np.ndarray:
        ww = full * z
        hh = ww / aspect
        return np.array([np.clip(cx, ww / 2, w - ww / 2), np.clip(cy, hh / 2, h - hh / 2), ww])
    return fit(ax, ay, zoom_a), fit(bx, by, zoom_b)


def ease(t: float) -> float:
    """Gentle start and stop with an even middle."""
    return t * t * (3 - 2 * t) * 0.6 + t * 0.4


def window(img: np.ndarray, view: np.ndarray, size: tuple[int, int], depth: np.ndarray | None = None,
           shift: float = 0.0) -> np.ndarray:
    W, H = size
    cx, cy, ww = view
    s = ww / W
    x0, y0 = cx - ww / 2 + s / 2 - 0.5, cy - ww * H / W / 2 + s / 2 - 0.5
    m = np.float32([[s, 0, x0], [0, s, y0]])
    if depth is None or not shift:
        return cv2.warpAffine(img, m, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    near = cv2.warpAffine(depth, m, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    gx = np.arange(W, dtype=np.float32) * s + x0
    gy = np.arange(H, dtype=np.float32) * s + y0
    mx = gx[None, :] + (near - 0.5) * (shift * ww)
    return cv2.remap(img, mx.astype(np.float32), np.repeat(gy[:, None], W, 1).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


class Picture:
    """A panel ready for the camera: mounted if small, scaled so sampling never aliases."""

    def __init__(self, image: Path, depth: Path | None, inset: bool, size: tuple[int, int]):
        img = load(image)
        self.aspect = size[0] / size[1]
        d = None
        if inset:
            img = mount(img, round(size[0] * 1.12), round(size[1] * 1.12))
        elif depth and depth.exists():
            d = cv2.imread(str(depth), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2]
        scale = 1.12 * size[0] / min(w, h * self.aspect)
        if abs(scale - 1) > 0.02:
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=interp)
        self.img, self.size, self.depth = img, size, None
        if d is not None:
            d = cv2.resize(d, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            # Wide smoothing bends the picture instead of tearing it at outlines.
            self.depth = cv2.GaussianBlur(d.astype(np.float32) / 255, (0, 0), size[0] / 60)

    def frames(self, count: int, fps: int, camera: str, focus: list[float], faces=()) -> Iterator[np.ndarray]:
        h, w = self.img.shape[:2]
        a, b = path(w, h, camera, focus, count / fps, self.aspect, faces)
        for i in range(count):
            t = i / max(1, count - 1)
            yield window(self.img, a + (b - a) * ease(t), self.size, self.depth, 0.012 * (t - 0.5))

    def still(self, camera: str, focus: list[float], seconds: float, faces=()) -> np.ndarray:
        h, w = self.img.shape[:2]
        return window(self.img, path(w, h, camera, focus, seconds, self.aspect, faces)[0], self.size)


def cover(img: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(width / w, height / h)
    r = cv2.resize(img, (max(width, round(w * s)), max(height, round(h * s))),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    y, x = (r.shape[0] - height) // 2, (r.shape[1] - width) // 2
    return r[y:y + height, x:x + width]


def encode(frames: Iterator[np.ndarray], out: Path, size: tuple[int, int], fps: int, crf: int,
           pix_fmt: str = "yuv420p") -> None:
    tmp = out.with_suffix(".tmp.mp4")
    vf = "scale=out_color_matrix=bt709:out_range=tv"
    proc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-vf", vf,
                             "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", pix_fmt,
                             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                             "-g", str(fps * 2), "-video_track_timescale", "12288", str(tmp)],
                            stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in frames:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    error = proc.stderr.read().decode(errors="replace")
    if proc.wait():
        raise PipelineError(f"ffmpeg could not encode {out.name}: {error[-1500:]}")
    tmp.replace(out)


def decode(video: Path, size: tuple[int, int]) -> Iterator[np.ndarray]:
    w, h = size
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE)
    try:
        while len(buf := proc.stdout.read(w * h * 3)) == w * h * 3:
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.terminate()
        proc.wait()


def h3_clip(comfy: Comfy, config: Config, shot: dict, first: np.ndarray, cache: Path) -> tuple[Path, Path | None]:
    """Bring a drawn panel to life: the clip, plus H3's own sound when it does the talking."""
    a = config["animate"]
    size = (a["width"], a["height"])
    frame = cache / f"first-{hashlib.sha256(first.tobytes()).hexdigest()[:20]}.png"
    if not frame.exists():
        cv2.imwrite(str(frame), cover(first, *size))
    graph = lambda voice: h3_graph(shot["prompt"], *size, shot["render_frames"], a["steps"], a["seed"], upload(frame),
                                   speech=voice, keep_audio=shot["speech"] == "h3")
    return clip_for(comfy, shot, size, cache, graph, "h3", 2, shot["prompt"], file_hash(frame), size, shot["render_frames"], a["steps"], a["seed"])


# Clips made with these tools are stored without naming them. Never change this with the defaults, or old clips are lost or mixed up.
UNNAMED = {**FILM_TOOLS, "film_lora": "minimax_h3_ref2v_lightx2v_turbo_4step_v0.1_resized_avg_rank_20_bf16.safetensors"}


def film_clip(comfy: Comfy, config: Config, shot: dict, refs: list[Path], cache: Path) -> tuple[Path, Path | None]:
    """A newly staged shot; `refs` are <Picture 1>, <Picture 2>... of its prompt."""
    a = config["animate"]
    size, seed = (a["width"], a["height"]), shot.get("seed", a["seed"])
    tools = {k: a[k] for k in ("film_model", "film_lora", "film_vae", "desmear")}
    if a.get("film_encoder"):
        tools["film_encoder"] = a["film_encoder"]
    graph = lambda voice: film_graph(shot["prompt"], *size, shot["render_frames"], a["film_steps"], seed, 
                                     [upload(f, f"{file_hash(f)[:16]}{f.suffix}") for f in refs], speech=voice,
                                     keep_audio=shot["speech"] == "h3", **tools)
    return clip_for(comfy, shot, size, cache, graph, "film", 1, shot["prompt"], [file_hash(f) for f in refs], size,
                    shot["render_frames"], a["film_steps"], seed, *([tools] if tools != UNNAMED else []))


def film_all(comfy: Comfy, config: Config, jobs: list[tuple[dict, list[Path]]], cache: Path) -> dict[str, tuple[Path, Path | None]]:
    """Film every shot, have them all reviewed, and film the faulty ones again with the reviewer's note. The best take of each is kept.

    jobs: shot or joined take, and its reference pictures. Returns id -> clip and, if H3 spoke, its sound.
    """
    from . import direct        # direct plans with this module's camera measures, so it cannot be imported at the top
    best: dict[str, tuple[int, Path, Path | None]] = {}
    todo = [(shot, shot, refs) for shot, refs in jobs]
    for take in range(1 + config["animate"]["retakes"]):
        filmed = [(shot, refs, *film_clip(comfy, config, attempt, refs, cache)) for shot, attempt, refs in todo]
        verdicts = direct.reviews(config, [(clip, shot) for shot, _, clip, _ in filmed], cache)
        todo = []
        for (shot, refs, clip, sound), verdict in zip(filmed, verdicts):
            log(f"review: {shot['id']} take {take + 1}: {verdict['score']}/10, {verdict['problem']}")
            if shot["id"] not in best or verdict["score"] > best[shot["id"]][0]:
                best[shot["id"]] = verdict["score"], clip, sound
            if verdict["score"] < 7:
                tags = {p["who"]: f"<Subject {i}>" for i, p in enumerate((p for p in shot["pictures"] if "who" in p), 1)}
                todo.append((shot, direct.corrected(shot, verdict["fix"], take + 1, tags), refs))
        if not todo:
            break
    return {k: (clip, sound) for k, (_, clip, sound) in best.items()}


def clip_for(comfy: Comfy, shot: dict, size: tuple[int, int], cache: Path, graph, *identity) -> tuple[Path, Path | None]:
    speech = shot["speech"]
    # Only words that are spoken in the picture; H3 moves somebody's lips to everything it hears.
    voice = audio.speech_track([l for l in shot["lines"] if l.get("lips", True)], shot["render_frames"] / 24, cache) if speech == "synced" else None
    key = digest(*identity, speech, voice.name if voice else None)
    clip, sound = cache / f"h3-{key}.mp4", cache / f"h3-{key}.flac"
    if clip.exists() and (speech != "h3" or sound.exists()):
        return clip, sound if speech == "h3" else None
    log(f"animate: {shot['id']} ({shot['render_frames']} frames, speech {speech}; takes a few minutes)")
    files = comfy.run(graph(upload(voice) if voice else None))
    images = sorted(f for f in files if f.suffix == ".png")
    if len(images) < 24:
        raise PipelineError(f"H3 returned only {len(images)} frames for {shot['id']}")
    if speech == "h3":
        made = next((f for f in files if f.suffix == ".flac"), None)
        if made is None:
            raise PipelineError(f"H3 returned no sound for {shot['id']}")
        shutil.move(made, sound)
    encode((load(f) for f in images), clip, size, 24, 8, "yuv444p")
    for f in images:
        f.unlink()
    return clip, sound if speech == "h3" else None


def enlarged(config: Config, clip: Path, clip_size: tuple[int, int], size: tuple[int, int], cache: Path) -> Path | None:
    """The clip redrawn at film size by an animation upscaler, about 0.1 s a frame on the GPU. None if the GPU is taken."""
    target = cache / f"big-{digest('big', 1, clip.name, size)}.mp4"
    if not target.exists():
        if free_vram_gb() < 1.5:
            log("sharpen: GPU is busy, enlarging without redrawing the lines")
            return None
        draft = target.with_suffix(".tmp.mp4")
        run_worker(config.path("comfy") / ".venv" / "bin" / "python", "vision",
                   {"task": "enlarge_clip", "device": "cuda", "clip": str(clip.resolve()), "from": clip_size, "to": size, "fps": 24,
                    "model": str(config.model("upscale_models/realesr-animevideov3.pth")), "out": str(draft.resolve())}, cache / "work")
        draft.replace(target)
    return target


def animated(clip: Path, clip_size: tuple[int, int], size: tuple[int, int], count: int) -> Iterator[np.ndarray]:
    """Play the clip; if the dialogue outlasts it, drift slowly in on its final frame."""
    last, i = None, 0
    for f in decode(clip, clip_size):
        if i == count:
            return
        last = cover(f, *size)
        yield last
        i += 1
    if last is None:
        raise PipelineError(f"Cannot decode {clip}")
    h, w = last.shape[:2]
    start = i
    while i < count:
        t = (i - start) / 24
        z = 1 - 0.035 * (1 - np.exp(-t / 4))
        yield window(last, np.array([w / 2, h / 2, w * z]), size)
        i += 1


def fade(frames: Iterator[np.ndarray], count: int) -> Iterator[np.ndarray]:
    for i, f in enumerate(frames):
        yield f if i >= count else (f.astype(np.float32) * ((i + 1) / (count + 1))).astype(np.uint8)


def graded(frames: Iterator[np.ndarray], layer: str, start: float, fps: int) -> Iterator[np.ndarray]:
    """What a layer of the story looks like, the same for all its shots: drained and unsteady dreams, bleached memories, golden legends."""
    if layer == "real":
        yield from frames
        return
    dark = glow = None
    for i, f in enumerate(frames):
        h, w = f.shape[:2]
        if dark is None:
            y, x = np.mgrid[0:h, 0:w].astype(np.float32)
            far = np.sqrt(((x / w - 0.5) / 0.5) ** 2 + ((y / h - 0.5) / 0.5) ** 2)
            dark = np.clip(1.15 - 0.62 * far ** 1.7, 0.08, 1)[..., None]
            glow = np.clip((far - 0.55) / 0.85, 0, 1)[..., None]
        t = start + i / fps
        p = f.astype(np.float32)
        grey = p.mean(2, keepdims=True)
        if layer == "nightmare":
            red = np.clip((p[..., 2:] - p[..., :2].max(2, keepdims=True) - 18) / 60, 0, 1)      # only blood red keeps its colour
            p = grey * (1 - red) * np.array([1.06, 0.98, 0.98], np.float32) * 0.86 + p * np.array([0.8, 0.8, 1.15], np.float32) * red
            beat = max(0.0, np.sin(t * 2 * np.pi * 1.7)) ** 6                                    # the heart
            p = ((p / 255) ** 1.18 * 255) * dark * (1 - 0.13 * beat)
            z, dx, dy = 1.045 + 0.012 * beat, 7 * np.sin(t * 9.1) + 4 * np.sin(t * 17.3), 6 * np.sin(t * 7.7 + 1) + 4 * np.sin(t * 15.1)
            m = np.float32([[z, 0, (1 - z) * w / 2 + dx * w / 1920], [0, z, (1 - z) * h / 2 + dy * w / 1920]])
            p = cv2.warpAffine(p, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        elif layer == "memory":
            p = (grey * 0.55 + p * 0.45) * 0.72 + np.array([78, 70, 62], np.float32)
            p = p * (1 - 0.8 * glow) + np.array([255, 250, 244], np.float32) * 0.8 * glow
        else:
            p = (grey * 0.35 + p * 0.65) * np.array([0.82, 0.97, 1.08], np.float32) * (0.35 + 0.65 * dark)
        yield np.clip(p, 0, 255).astype(np.uint8)


def guides(shot: dict, pictures: dict[str, dict]) -> list[Path]:
    """The drawn files behind <Picture 1>, <Picture 2>... of a filmed shot."""
    return [Path(r["file"]) if "file" in r else Path(pictures[r["panel"]]["clean"]) for r in shot.get("pictures", [])]


def real_cuts(clip: Path, size: tuple[int, int], planned: list[int], reach: int = 14) -> list[int]:
    """Where a joined take really cuts. H3 misses the second it was given by a few frames."""
    small, change, last = (96, 54), [0.0], None
    for f in decode(clip, size):
        f = cv2.resize(f, small, interpolation=cv2.INTER_AREA).astype(np.float32)
        if last is not None:
            change.append(float(np.abs(f - last).mean()))
        last = f
    usual, out = float(np.median(change)), []
    for p in planned:
        lo, hi = max(1, p - reach), min(len(change), p + reach + 1)
        best = max(range(lo, hi), key=lambda i: change[i], default=p)
        out.append(best if lo < hi and change[best] > max(9.0, 4 * usual) else p)
    return out


def parts_of(clip: Path, lengths: list[int], size: tuple[int, int], cache: Path) -> list[Path]:
    """The shots of a joined take. Timing stays as planned, because the lips follow it; where the picture cuts too early or too late, the
    nearest right frame is held instead of flashing the wrong shot."""
    starts = [sum(lengths[:n]) for n in range(len(lengths))]
    out = [cache / f"part-{digest('part', 2, clip.name, a, n, starts)}.mp4" for a, n in zip(starts, lengths)]
    if not all(f.exists() for f in out):
        cuts = real_cuts(clip, size, starts[1:])
        frames = list(decode(clip, size))
        for k, (f, a, n) in enumerate(zip(out, starts, lengths)):
            first = cuts[k - 1] if k else 0
            last = (cuts[k] if k < len(cuts) else len(frames)) - 1
            encode((frames[min(max(i, first), last, len(frames) - 1)] for i in range(a, a + n)), f, size, 24, 8)
    return out


def render_shots(config: Config, shots: dict, pictures: dict[str, dict], cache: Path, out: Path,
                 log_file: Path, references: dict[Path, Path] | None = None) -> tuple[list[Path], dict[str, Path]]:
    """pictures: panel id -> {"image", "depth", "inset"}. `references` replaces filmed shots' guide pictures with tidied ones.
    Also returns the shots whose dialogue H3 spoke."""
    v, a = config["video"], config["animate"]
    size, fps, done = (v["width"], v["height"]), v["fps"], []
    out.mkdir(parents=True, exist_ok=True)
    clips: dict[str, Path] = {}
    spoken: dict[str, Path] = {}
    with Comfy(config, log_file) as comfy:
        takes = shots.get("takes", [])
        within = {sid for t in takes for sid in t["shots"]}
        alone = [s for s in shots["shots"] if s["mode"] == "film" and s["id"] not in within]
        jobs = [(s, [(references or {}).get(f, f) for f in guides(s, pictures)]) for s in [*takes, *alone]]
        made = film_all(comfy, config, jobs, cache) if jobs else {}
        for take in takes:
            within_ = [s for s in shots["shots"] if s["id"] in take["shots"]]
            clips |= dict(zip((s["id"] for s in within_), parts_of(made[take["id"]][0], [s["frames"] for s in within_], (a["width"], a["height"]), cache)))
        for s in alone:
            clips[s["id"]], sound = made[s["id"]]
            if sound:
                spoken[s["id"]] = sound
        for s in (s for s in shots["shots"] if s["mode"] not in ("camera", "film", "still")):
            p = pictures[s["panel"]]
            still = Picture(p["image"], None, p["inset"], size).still(s["camera"], s["focus"], s["frames"] / fps, s.get("faces", ()))
            clips[s["id"]], sound = h3_clip(comfy, config, s, still, cache)
            if sound:
                spoken[s["id"]] = sound
    for i, s in enumerate(shots["shots"], 1):
        p, clip = pictures[s["panel"]], clips.get(s["id"])
        key = digest("shot", RENDER_VERSION, size, fps, v["crf"], s["frames"], s["camera"], s["focus"], s.get("faces", []), s["fade_in"],
                     p["inset"], file_hash(p["image"]), file_hash(p["depth"]) if p["depth"] else None,
                     s["still"] if s["mode"] == "still" else (clip.name, a["sharpen"]) if clip else None,
                     *([s["layer"], s["start_frame"], 1] if s.get("layer", "real") != "real" else []))
        target = cache / f"shot-{key}.mp4"
        if not target.exists():
            log(f"render: {s['id']} {i}/{len(shots['shots'])} ({s['frames'] / fps:.1f}s, {s['mode']})")
            if clip:
                large = enlarged(config, clip, (a["width"], a["height"]), size, cache) if a["sharpen"] else None
                frames = animated(large or clip, size if large else (a["width"], a["height"]), size, s["frames"])
            elif s["mode"] == "still":
                black = np.zeros((size[1], size[0], 3), np.uint8)
                frames = (black for _ in range(s["frames"])) if s["still"] == "black" else \
                    Picture(Path(s["still"]), None, False, size).frames(s["frames"], fps, s["camera"], s["focus"])
            else:
                frames = Picture(p["image"], p["depth"], p["inset"], size).frames(s["frames"], fps, s["camera"], s["focus"], s.get("faces", ()))
            if clip:
                frames = graded(frames, s.get("layer", "real"), s["start_frame"] / fps, fps)
            encode(fade(frames, 9) if s["fade_in"] else frames, target, size, fps, v["crf"])
        done.append(target)
    return done, spoken


def concat(parts: list[Path], out: Path) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    run_cmd(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", 0, "-i", listing, "-c", "copy", out])
    listing.unlink()
