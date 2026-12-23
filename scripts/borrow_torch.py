"""Clone torch and the packages it needs out of the environment that runs this script.

usage: <ComfyUI python> scripts/borrow_torch.py TARGET_SITE_PACKAGES
ComfyUI already holds 6 GB of torch and CUDA libraries. On btrfs or XFS the clone shares their
disk blocks, so it is instant and free; elsewhere it is a plain copy. The source is only read.
"""
import importlib.metadata as metadata
import re
import subprocess
import sys
from pathlib import Path

target = Path(sys.argv[1]).resolve()
found = {}


def walk(name: str) -> None:
    name = re.sub(r"[-_.]+", "-", name).lower()
    if name in found:
        return
    try:
        found[name] = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return          # an optional or platform-specific requirement
    for need in found[name].requires or []:
        if "extra ==" not in need:
            walk(re.match(r"[\w.\-]+", need)[0])


walk("torch")
walk("torchaudio")
for d in metadata.distributions():          # the CUDA libraries hide behind extras of cuda-toolkit
    if (d.name or "").lower().startswith("nvidia-"):
        walk(d.name)
if not {"torch", "torchaudio"} <= found.keys():
    sys.exit("torch and torchaudio are not both installed here")
root = Path(found["torch"].locate_file("")).resolve()
if root == target:
    sys.exit("source and target are the same environment")
files = sorted({str(f) for d in found.values() for f in d.files or [] if not str(f).startswith("..") and (root / f).is_file()})
subprocess.run(["xargs", "-0", "cp", "--parents", "--reflink=auto", "--remove-destination", "-t", str(target), "--"],
               input="\0".join(files).encode(), cwd=root, check=True)
print(f"borrowed torch {found['torch'].version} and {len(found) - 1} packages it needs")
