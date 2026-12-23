"""ComfyUI as a private, short-lived render server, plus the three graphs we need."""
from __future__ import annotations

import json
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from .core import crowded, ROOT, Busy, Config, PipelineError, log, playing, require_memory, server

PORT = 8192
# What films a shot unless config.toml names something else.
FILM_TOOLS = {"film_model": "minimax_h3_ref2va_pruned_w4a8_mixed.safetensors",
              "film_lora": "minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors",
              "film_vae": "minimax_h3_video_vae_int8_convrot.safetensors", "desmear": False}
URL = f"http://127.0.0.1:{PORT}"
BASE = ROOT / "runtime" / "comfy"
OWN_PYTHON = ROOT / "runtime" / "comfy-venv" / "bin" / "python"


def interpreter(config: Config, fast: bool = True) -> Path:
    """Our copy of ComfyUI's environment, if setup made one: its fast int8 kernels need a CUDA 13 PyTorch."""
    return OWN_PYTHON if fast and OWN_PYTHON.exists() else config.path("comfy") / ".venv" / "bin" / "python"


def _get(path: str, timeout: float = 30) -> bytes:
    with urllib.request.urlopen(URL + path, timeout=timeout) as r:
        return r.read()


def alive() -> bool:
    try:
        _get("/system_stats", 2)
        return True
    except OSError:
        return False


def prepare_base(config: Config) -> None:
    """Our own base directory: the user's ComfyUI install is only read, never changed."""
    for d in ("input", "output", "temp", "user", "custom_nodes"):
        (BASE / d).mkdir(parents=True, exist_ok=True)
    link = BASE / "models"
    if not link.is_symlink() and not link.exists():
        link.symlink_to(config.path("models"), target_is_directory=True)


class Comfy:
    """Starts on first use, so a fully cached run needs no GPU."""

    def __init__(self, config: Config, log_file: Path, cpu: bool = False, fast: bool = True):
        self.config, self.log_file, self._ctx, self.nodes, self.fast = config, log_file, None, {}, fast
        self.cpu, self.device = cpu, ["--cpu"] if cpu else ["--lowvram", "--fp16-vae", "--enable-triton-backend"]

    def __enter__(self) -> "Comfy":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        if self._ctx:
            return
        if alive():
            raise PipelineError(f"Port {PORT} is already in use by another ComfyUI")
        home = self.config.path("comfy")
        python = interpreter(self.config, self.fast)
        if not python.exists():
            raise PipelineError(f"ComfyUI interpreter not found: {python}")
        if not self.cpu:
            require_memory(self.config, "comfy")
        prepare_base(self.config)
        log("comfy: starting")
        # RAM is the bottleneck on a 16 GB machine: no pinned memory, no node cache.
        self._ctx = server([python, home / "main.py", "--listen", "127.0.0.1", "--port", PORT,
                            "--base-directory", BASE, "--disable-auto-launch", "--disable-api-nodes",
                            "--disable-pinned-memory", "--cache-none", *self.device], self.log_file, alive, 300)
        self._ctx.__enter__()
        self.nodes = json.loads(_get("/object_info", 120))

    def stop(self) -> None:
        if self._ctx:
            self._ctx.__exit__(None, None, None)
            self._ctx = None

    def run(self, graph: dict, timeout: float = 5400) -> list[Path]:
        """Queue a graph, wait, and return the files it saved."""
        unfinished = [v for node in graph.values() for v in node["inputs"].values() if isinstance(v, str)
                      and v.endswith(".safetensors") and any(self.config.path("models").glob(f"*/{v}.aria2"))]
        if unfinished:
            raise PipelineError(f"Still downloading: {', '.join(unfinished)}. See scripts/download_models.sh --status")
        self.start()
        validate(graph, self.nodes)
        body = json.dumps({"prompt": graph, "client_id": uuid.uuid4().hex}).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    f"{URL}/prompt", body, {"Content-Type": "application/json"}), timeout=60) as r:
                pid = json.loads(r.read())["prompt_id"]
        except urllib.error.HTTPError as e:
            raise PipelineError(f"ComfyUI rejected the graph: {e.read().decode(errors='replace')[:1500]}") from e
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            time.sleep(2)
            if not self.cpu and (playing(self.config) or crowded()):
                self.stop()             # hand the graphics card over at once; this one job starts again later
                raise Busy("A game was started" if playing(self.config) else "The memory is almost full")
            try:
                done = json.loads(_get(f"/history/{pid}")).get(pid)
            except OSError as e:
                raise PipelineError(f"ComfyUI stopped responding (out of memory?); see {self.log_file}") from e
            if not done:
                continue
            if done["status"]["status_str"] != "success":
                errors = [m[1] for m in done["status"]["messages"] if m[0] == "execution_error"]
                detail = errors[0] if errors else {}
                raise PipelineError(f"ComfyUI: {detail.get('node_type')}: {detail.get('exception_message', 'failed')}")
            return [BASE / f["type"] / f["subfolder"] / f["filename"]
                    for o in done["outputs"].values() for k in ("images", "audio") for f in o.get(k, [])]
        raise PipelineError(f"ComfyUI job exceeded {timeout / 60:.0f} minutes")


def validate(graph: dict, nodes: dict) -> None:
    """Catch a missing node, model or input before any model is loaded."""
    problems = []
    for nid, node in graph.items():
        info = nodes.get(node["class_type"])
        if not info:
            problems.append(f"node {node['class_type']} is not installed")
            continue
        for name, spec in info["input"].get("required", {}).items():
            if name not in node["inputs"]:
                problems.append(f"{node['class_type']}.{name} is not set")
        known = {**info["input"].get("required", {}), **info["input"].get("optional", {})}
        for name, value in node["inputs"].items():
            if name not in known and name.split(".")[0] in known:
                continue                                # one slot of a growing input such as ref_images
            if name not in known:
                problems.append(f"{node['class_type']} has no input {name}")
                continue
            kind = known[name][0]
            options = kind if isinstance(kind, list) else (known[name][1].get("options") if kind == "COMBO" else None)
            if options and not isinstance(value, list) and value not in options and name not in ("image", "audio"):
                problems.append(f"{node['class_type']}.{name}: {value!r} is not available")
    if problems:
        raise PipelineError("ComfyUI cannot run this graph:\n  - " + "\n  - ".join(problems))


def upload(file: Path, name: str | None = None) -> str:
    """Place an image or a sound in our private ComfyUI input folder."""
    name = name or file.name
    (BASE / "input").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(file, BASE / "input" / name)
    return name


def n(kind: str, **inputs) -> dict:
    return {"class_type": kind, "inputs": inputs}


def h3_graph(prompt: str, width: int, height: int, frames: int, steps: int, seed: int, first_frame: str | None = None,
             speech: str | None = None, keep_audio: bool = False) -> dict:
    """MiniMax H3. `speech` is a sound file pinned to the start of the clip, which the lips then follow."""
    graph = {
        "unet": n("UNETLoader", unet_name="minimax_h3_fl2va_pruned_w4a8_mixed.safetensors", weight_dtype="default"),
        "attn": n("ModelAttentionBackend", model=["unet", 0], attention="comfy kitchen attention"),
        "shift": n("MiniMaxH3SigmaShift", model=["attn", 0], shift_video=12.0, shift_audio=3.0),
        "clip": n("CLIPLoader", clip_name="qwen3vl_4b_int8_convrot.safetensors", type="krea2", device="default"),
        "proj": n("ClipProjApply", clip=["clip", 0], projection="mmh3-4b-ClipProj-v3-mlp.safetensors"),
        "vae": n("VAELoader", vae_name="minimax_h3_video_vae_int8_convrot.safetensors"),
        "cond": n("MiniMaxH3ImageToVideo", clip=["proj", 0], vae=["vae", 0], prompt=prompt, width=width,
                  height=height, length=frames),
        "guide": n("BasicGuider", model=["shift", 0], conditioning=["cond", 0]),
        "sampler": n("KSamplerSelect", sampler_name="euler"),
        "sigmas": n("BasicScheduler", model=["shift", 0], scheduler="simple", steps=steps, denoise=1.0),
        "noise": n("RandomNoise", noise_seed=seed),
        "sample": n("SamplerCustomAdvanced", noise=["noise", 0], guider=["guide", 0], sampler=["sampler", 0],
                    sigmas=["sigmas", 0], latent_image=["cond", 1]),
        "decode": n("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix="h3/frame"),
    }
    if first_frame:
        graph["first"] = n("LoadImage", image=first_frame)
        graph["cond"]["inputs"]["first_frame"] = ["first", 0]
    if speech or keep_audio:
        graph["audio_vae"] = n("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors")
    if speech:
        graph["speech"] = n("LoadAudio", audio=speech)
        graph["pin"] = n("MiniMaxH3AddGuide", positive=["cond", 0], latent=["cond", 1], audio_vae=["audio_vae", 0],
                         audio=["speech", 0], frame_idx=0)
        graph["guide"]["inputs"]["conditioning"] = ["pin", 0]
    if keep_audio:
        graph["decode_audio"] = n("VAEDecodeAudio", samples=["sample", 0], vae=["audio_vae", 0])
        graph["save_audio"] = n("SaveAudio", audio=["decode_audio", 0], filename_prefix="h3/sound")
    return graph


def film_graph(prompt: str, width: int, height: int, frames: int, steps: int, seed: int, pictures: list[str],
               voices: list[str] = (), speech: str | None = None, keep_audio: bool = False, film_model: str = FILM_TOOLS["film_model"],
               film_lora: str = FILM_TOOLS["film_lora"], film_vae: str = FILM_TOOLS["film_vae"], desmear: bool = False,
               film_encoder: str = "") -> dict:
    """MiniMax H3 Ref2VA: a new shot from reference pictures (<Picture n>) and voice samples (<Audio n>).

    A 4-step LoRA trained on reference shots replaces the usual 20 steps. `speech` is pinned to the start of the clip as in h3_graph.
    """
    graph = h3_graph(prompt, width, height, frames, steps, seed, speech=speech, keep_audio=keep_audio or bool(voices))
    graph["unet"]["inputs"]["unet_name"], graph["vae"]["inputs"]["vae_name"] = film_model, film_vae
    if film_encoder:        # the 32B H3 was trained with, instead of the 4B stand-in: it keeps apart who does what
        graph["clip"] = n("CLIPLoader", clip_name=film_encoder, type="minimax", device="default")
        del graph["proj"]
    graph["fast"] = n("LoraLoaderModelOnly", model=["unet", 0], strength_model=1.0,
                      lora_name=film_lora)
    graph["attn"]["inputs"]["model"] = ["fast", 0]
    refs = {}
    for i, name in enumerate(pictures):
        graph[f"picture{i}"] = n("LoadImage", image=name)
        refs[f"ref_images.ref_image_{i}"] = [f"picture{i}", 0]
    for i, name in enumerate(voices):
        graph[f"voice{i}"] = n("LoadAudio", audio=name)
        refs[f"ref_audios.ref_audio_{i}"] = [f"voice{i}", 0]
    if voices:
        refs["audio_vae"] = ["audio_vae", 0]
    graph["cond"] = n("MiniMaxH3ReferenceToVideo", clip=["clip" if film_encoder else "proj", 0], vae=["vae", 0], prompt=prompt, width=width,
                      height=height, length=frames, ref_image_size="match", **refs)
    if desmear:
        # H3 packs four frames into one token, too few for a fast limb. Stretch only the fast moments in time, redraw those in
        # two steps, and play them back at normal speed. Nodes: HyRo34/Minimax-H3-Temporal-Latent-Upscaler.
        model, seen = graph["guide"]["inputs"]["model"], graph["guide"]["inputs"]["conditioning"]
        graph |= {
            "stretch": n("MiniMaxH3TemporalUpscaler", samples=["sample", 0], conditioning=seen,
                         checkpoint="minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors",
                         motion_mode="auto_adaptive_4x (1x/2x/3x/4x)", spatial_scale=1.0, spatial_checkpoint="auto", manual_ranges="",
                         four_x_method="auto", latent_sharpen=0.0, hold_map_override="", rf_steps="auto"),
            "fast_part": n("MiniMaxH3CropMotionWindow", samples=["stretch", 0], conditioning=["stretch", 1], handle_blocks=1),
            "sigmas2": n("MiniMaxH3UpscaleSchedule", model=model, samples=["fast_part", 0], scheduler="distilled_2step", total_steps=12,
                         inject=0.42, skip_if_unmasked=True),
            "guide2": n("BasicGuider", model=model, conditioning=["fast_part", 1]),
            "sampler2": n("MiniMaxH3DMADReNoiseSampler", s_noise=1.0, renoise_min_sigma=0.0),
            "sample2": n("SamplerCustomAdvanced", noise=["noise", 0], guider=["guide2", 0], sampler=["sampler2", 0], sigmas=["sigmas2", 0],
                         latent_image=["fast_part", 0]),
            "merge": n("MiniMaxH3MergeMotionWindow", full_samples=["stretch", 0], sampled_crop=["sample2", 0], stitch_plan=["fast_part", 2]),
            "decode": n("MiniMaxH3TemporalVAEDecode", samples=["merge", 0], vae=["vae", 0], hold_map=["stretch", 2], trim_tail_padding=True,
                        unload_models_first=True, post_sharpen=0.0)}
    return graph


def sfx_graph(text: str, seconds: float, seed: int) -> dict:
    return {
        "model": n("CheckpointLoaderSimple", ckpt_name="stable_audio_3_small_sfx.safetensors"),
        "clip": n("CLIPLoader", clip_name="t5gemma_b_b_ul2.safetensors", type="stable_audio", device="default"),
        "pos": n("CLIPTextEncode", clip=["clip", 0], text=text),
        "neg": n("CLIPTextEncode", clip=["clip", 0], text=""),
        "latent": n("EmptyLatentAudio", seconds=seconds, batch_size=1),
        "sample": n("KSampler", model=["model", 0], positive=["pos", 0], negative=["neg", 0],
                    latent_image=["latent", 0], seed=seed, steps=8, cfg=1.0, sampler_name="lcm",
                    scheduler="simple", denoise=1.0),
        "decode": n("VAEDecodeAudio", samples=["sample", 0], vae=["model", 2]),
        "save": n("SaveAudio", audio=["decode", 0], filename_prefix="sfx/clip"),
    }


def music_graph(tags: str, seconds: float, bpm: int, key: str, seed: int) -> dict:
    return {
        "model": n("CheckpointLoaderSimple", ckpt_name="ace_step_1.5_turbo_aio.safetensors"),
        "shift": n("ModelSamplingAuraFlow", model=["model", 0], shift=3.0),
        "pos": n("TextEncodeAceStepAudio1.5", clip=["model", 1], tags=tags, lyrics="[Instrumental]", seed=seed,
                 bpm=bpm, duration=seconds, timesignature="4", language="unknown", keyscale=key,
                 generate_audio_codes=True, cfg_scale=2.0, temperature=0.85, top_p=0.9, top_k=0, min_p=0.0),
        "neg": n("ConditioningZeroOut", conditioning=["pos", 0]),
        "latent": n("EmptyAceStep1.5LatentAudio", seconds=seconds, batch_size=1),
        "sample": n("KSampler", model=["shift", 0], positive=["pos", 0], negative=["neg", 0],
                    latent_image=["latent", 0], seed=seed, steps=8, cfg=1.0, sampler_name="euler",
                    scheduler="simple", denoise=1.0),
        "decode": n("VAEDecodeAudio", samples=["sample", 0], vae=["model", 2]),
        "save": n("SaveAudio", audio=["decode", 0], filename_prefix="music/track"),
    }
