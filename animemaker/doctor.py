"""Check that everything a run needs is in place."""
from __future__ import annotations

import shutil
import subprocess

from . import comfy
from .core import ROOT, Config, PipelineError, free_ram_gb, free_vram_gb


def doctor(config: Config, graphs: bool) -> bool:
    ok = True

    def check(name: str, good: bool, hint: str = "", required: bool = True) -> None:
        nonlocal ok
        ok &= good or not required
        print(f"  {'ok  ' if good else 'FAIL' if required else 'note'}  {name}" + (f"  ->  {hint}" if not good and hint else ""))

    print("Programs")
    for tool in ("ffmpeg", "ffprobe", "nvidia-smi"):
        check(tool, bool(shutil.which(tool)), "install it with your package manager")
    check("tesseract", bool(shutil.which("tesseract")), "optional: cross-checks the transcription", False)
    python = config.path("comfy") / ".venv/bin/python"
    check("ComfyUI", python.exists(), f"expected at {config.path('comfy')}")
    fast = subprocess.run([str(comfy.interpreter(config)), "-c", "import torch, sys; sys.exit(int(torch.version.cuda.split('.')[0]) < 13)"],
                          capture_output=True).returncode == 0
    check("CUDA 13 PyTorch for ComfyUI", fast, "run scripts/setup.sh: without it H3 runs on slow fallback code", False)
    check("ClipProj node", (comfy.BASE / "custom_nodes/ComfyUI-ClipProj/__init__.py").exists(), "run scripts/setup.sh")
    tts = config.path("tts_python")
    installed = tts.exists() and subprocess.run([str(tts), "-c", "import chatterbox, soundfile"], capture_output=True).returncode == 0
    check("Chatterbox", installed, "run scripts/setup.sh")

    print("Models")
    for row in (ROOT / "scripts/models.tsv").read_text().splitlines():
        if row.startswith("#"):
            continue
        name, size = row.split("\t")[:2]
        file = config.path("models") / name
        ready = file.exists() and file.stat().st_size == int(size) and not file.with_name(file.name + ".aria2").exists()
        if not ready or int(size) > 1e8:
            check(name, ready, "run scripts/download_models.sh")

    print("Memory available now")
    for stage in ("tts", "comfy"):
        ram, vram = config["limits"][f"{stage}_ram_gb"], config["limits"][f"{stage}_vram_gb"]
        check(f"{stage}: RAM {free_ram_gb():.1f}/{ram} GB, VRAM {free_vram_gb():.1f}/{vram} GB",
              free_ram_gb() >= ram and free_vram_gb() >= vram, "close games and other GPU programs", False)

    if graphs:
        print("ComfyUI graphs")
        a = config["animate"]
        (comfy.BASE / "input").mkdir(parents=True, exist_ok=True)
        samples = {"H3 video": comfy.h3_graph("x", a["width"], a["height"], 124, a["steps"], 1, "x.png"),
                   "H3 with our voice": comfy.h3_graph("x", a["width"], a["height"], 124, a["steps"], 1, "x.png", speech="x.wav"),
                   "H3 speaking": comfy.h3_graph("x", a["width"], a["height"], 124, a["steps"], 1, "x.png", keep_audio=True),
                   "H3 film": comfy.film_graph("x", a["width"], a["height"], 124, a["film_steps"], 1, ["x.png"] * 3, speech="x.wav"),
                   "sound effects": comfy.sfx_graph("x", 5.0, 1), "music": comfy.music_graph("x", 30.0, 90, "D minor", 1)}
        try:
            with comfy.Comfy(config, ROOT / "runtime/doctor.log", cpu=True) as server:
                server.start()
                for name, graph in samples.items():
                    try:
                        comfy.validate(graph, server.nodes)
                        check(name, True)
                    except PipelineError as e:
                        check(name, False, str(e))
        except PipelineError as e:
            check("ComfyUI starts", False, str(e))
    return ok
