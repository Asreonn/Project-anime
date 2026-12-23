"""Shared plumbing: configuration, caching, stage bookkeeping, memory guards."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent


class PipelineError(RuntimeError):
    """A problem the user can act on; printed without a traceback."""


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# --- files -----------------------------------------------------------------

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(*parts: Any) -> str:
    """Stable short hash of JSON-able values; Paths count by content."""
    def norm(v: Any) -> Any:
        return file_hash(v) if isinstance(v, Path) else v
    blob = json.dumps([norm(p) for p in parts], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


# --- configuration ---------------------------------------------------------

class Config:
    def __init__(self, path: Path | None = None):
        self.file = (path or ROOT / "config.toml").resolve()       # file names go into cache keys
        self.data = tomllib.loads(self.file.read_text(encoding="utf-8"))

    def __getitem__(self, section: str) -> dict[str, Any]:
        return self.data[section]

    def path(self, name: str) -> Path:
        p = Path(self.data["paths"][name]).expanduser()
        return p if p.is_absolute() else self.file.parent / p

    def model(self, relative: str) -> Path:
        p = self.path("models") / relative
        if not p.exists() or p.with_name(p.name + ".aria2").exists():
            raise PipelineError(f"Model not ready: {relative}. Run scripts/download_models.sh")
        return p


# --- one chapter, one selection --------------------------------------------

@dataclass
class Run:
    """`chapter` holds work shared by every selection; `dir` one selection's results."""
    config: Config
    title: str
    number: int
    selection: tuple[int, int] | None = None
    force: frozenset[str] = frozenset()

    @property
    def chapter(self) -> Path:
        return self.config.path("workspace") / self.title / f"ch{self.number:02d}"

    @property
    def dir(self) -> Path:
        if self.selection is None:
            return self.chapter / "full"
        return self.chapter / "panels-{:03d}-{:03d}".format(*self.selection)

    @property
    def cache(self) -> Path:
        p = self.config.path("workspace") / ".cache"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def stage(self, name: str, output: Path, inputs: list[Any], build: Callable[[], Any]) -> Any:
        """Build a JSON artifact unless it is current. Hand-edited files are never overwritten."""
        state_file = output.parent / ".state.json"
        state = read_json(state_file) if state_file.exists() else {}
        key, seen = digest(name, *inputs), state.get(output.name, {})
        if output.exists() and name not in self.force:
            if seen.get("content") != file_hash(output):
                stale = "" if seen.get("key") == key else " (its inputs changed since)"
                log(f"{name}: keeping your edited {output.name}{stale}")
                return read_json(output)
            if seen.get("key") == key:
                log(f"{name}: up to date")
                return read_json(output)
        log(f"{name}: running")
        started = time.monotonic()
        data = build()
        write_json(output, data)
        state[output.name] = {"key": key, "content": file_hash(output),
                              "seconds": round(time.monotonic() - started, 1)}
        write_json(state_file, state)
        log(f"{name}: done in {state[output.name]['seconds']}s")
        return data


# --- processes -------------------------------------------------------------

def run_cmd(args: list[Any], **kw: Any) -> subprocess.CompletedProcess:
    args = [str(a) for a in args]
    done = subprocess.run(args, capture_output=True, text=True, **kw)
    if done.returncode:
        raise PipelineError(f"{Path(args[0]).name} failed ({done.returncode}):\n{done.stderr[-2500:]}")
    return done


def run_worker(python: Path, script: str, job: dict, cwd: Path, config: Config | None = None) -> dict:
    """Run a model worker in its own interpreter so all of its memory is freed on exit. With `config` it makes way for a game."""
    if not python.exists():
        raise PipelineError(f"Missing interpreter {python}. Run scripts/setup.sh")
    cwd.mkdir(parents=True, exist_ok=True)
    job_file, result_file = cwd / f".{script}.job.json", cwd / f".{script}.result.json"
    write_json(job_file, job)
    result_file.unlink(missing_ok=True)
    worker = Path(__file__).parent / "workers" / f"{script}.py"
    with subprocess.Popen([str(python), str(worker), str(job_file), str(result_file)]) as process:
        try:
            while process.poll() is None:
                time.sleep(0.2)
                if config and (playing(config) or crowded()):
                    raise Busy("A game was started" if playing(config) else "The memory is almost full")
        except BaseException:
            process.terminate()
            raise
    code = process.returncode
    if code or not result_file.exists():
        hint = " (killed: out of memory?)" if code in (-9, 137) else ""
        raise PipelineError(f"Worker {script} failed with exit code {code}{hint}; see the output above")
    return read_json(result_file)


@contextlib.contextmanager
def server(args: list[Any], log_file: Path, ready: Callable[[], bool], timeout: float, env: dict | None = None):
    """Start a model server, wait until it answers, and always stop it."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w") as out:
        proc = subprocess.Popen([str(a) for a in args], stdout=out, stderr=subprocess.STDOUT,
                                env={**os.environ, **(env or {})}, start_new_session=True)
        try:
            deadline = time.monotonic() + timeout
            while not ready():
                if proc.poll() is not None or time.monotonic() > deadline:
                    tail = log_file.read_text(errors="replace")[-900:]
                    raise PipelineError(f"{Path(str(args[0])).name} did not start; {log_file}:\n{tail}")
                time.sleep(1)
            yield proc
        finally:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


# --- memory ----------------------------------------------------------------

def memory_gb(kind: str) -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(f"{kind}:"):
            return int(line.split()[1]) / 1e6
    return 0.0


def free_ram_gb() -> float:
    return memory_gb("MemAvailable")


def crowded() -> bool:
    """Almost no memory and swap left. At 90% of both, systemd-oomd ends the user's whole desktop session, so we let go before."""
    total = memory_gb("SwapTotal")
    return total > 0 and memory_gb("SwapFree") < 0.2 * total and free_ram_gb() < 0.17 * memory_gb("MemTotal")


def free_vram_gb() -> float:
    if not shutil.which("nvidia-smi"):
        return 0.0
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) / 1000 if out else 0.0


class Busy(PipelineError):
    """The machine is needed for something else right now; the same work can continue later."""


class NoQuota(Busy):
    """The director's free questions are used up until some later hour."""


def playing(config: Config) -> bool:
    """Whether a program we must not disturb, such as a Steam game, is running."""
    # Whole arguments are compared, so a shell or editor that merely mentions a game does not count.
    marks = [m.encode().split() for m in config["limits"]["yield_to"]]
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = entry.read_bytes().split(b"\0")
        except OSError:
            continue                    # it ended while we looked
        if any(all(a.startswith(w) for a, w in zip(args[i:], m)) for m in marks for i in range(len(args) - len(m) + 1)):
            return True
    return False


def swap_needed(config: Config, stage: str) -> float:
    return min(config["limits"].get(f"{stage}_swap_gb", 0.0), 0.6 * memory_gb("SwapTotal"))


def wait_until_free(config: Config) -> None:
    """Return once no game has been running, and the largest model has fitted, for a whole minute."""
    limits, calm = config["limits"], 0
    while calm < 6:
        fits = free_ram_gb() >= limits["comfy_ram_gb"] and free_vram_gb() >= limits["comfy_vram_gb"] and memory_gb("SwapFree") >= swap_needed(config, "comfy")
        calm = calm + 1 if fits and not playing(config) else 0
        time.sleep(10)


def require_memory(config: Config, stage: str) -> None:
    if playing(config):
        raise Busy("A game is running")
    ram, vram = config["limits"][f"{stage}_ram_gb"], config["limits"][f"{stage}_vram_gb"]
    have_ram, have_vram, swap = free_ram_gb(), free_vram_gb(), swap_needed(config, stage)
    if memory_gb("SwapFree") < swap:
        raise Busy(f"Not enough free swap for the {stage} stage: {memory_gb('SwapFree'):.1f}/{swap:.1f} GB. Close some programs")
    if have_ram < ram or have_vram < vram:
        raise Busy(
            f"Not enough free memory for the {stage} stage: RAM {have_ram:.1f}/{ram} GB, "
            f"VRAM {have_vram:.1f}/{vram} GB. Close games or other GPU programs and run the same "
            f"command again; finished work is kept.")


def fail(message: str) -> None:
    print(f"\nERROR: {message}", file=sys.stderr)
