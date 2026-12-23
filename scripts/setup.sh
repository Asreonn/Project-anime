#!/usr/bin/env bash
# Create the environments and fetch the one ComfyUI node we need. Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
clipproj=c01ba8fb8f41b4f2094dbd0b185cdc238fb6134c
chatterbox=ab55923c27757c90cfcc407baa57dc25a7d25217

[[ -x .venv/bin/python ]] || uv venv --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt

node=runtime/comfy/custom_nodes/ComfyUI-ClipProj
if [[ $(git -C "$node" rev-parse --show-toplevel 2>/dev/null) != "$PWD/$node" ]]; then
  git clone -q https://github.com/nicolab28/ComfyUI-ClipProj "$node"
fi
git -C "$node" checkout -q "$clipproj"

[[ -x runtime/tts/bin/python ]] || uv venv --python 3.12 runtime/tts
# Chatterbox pins torch 2.6, a 2.5 GB download. ComfyUI's newer torch works too and is already here.
# gradio only serves Chatterbox's demo page.
overrides=(gradio\;python_version\<\'3\')
comfy=$(sed -n 's/^comfy *= *"\([^"]*\)".*/\1/p' config.toml)
comfy_python=${comfy/#\~/$HOME}/.venv/bin/python
if [[ -x $comfy_python ]] && ! runtime/tts/bin/python -c "import torch, torchaudio" 2>/dev/null; then
  "$comfy_python" scripts/borrow_torch.py "$(runtime/tts/bin/python -c 'import site; print(site.getsitepackages()[0])')"
  runtime/tts/bin/python -c "import torch, torchaudio"      # stop here rather than download 2.5 GB unnoticed
fi
if have=$(runtime/tts/bin/python -c "import torch, torchaudio; print(torch.__version__, torchaudio.__version__)" 2>/dev/null); then
  read -r torch torchaudio <<<"$have"
  overrides+=("torch==$torch" "torchaudio==$torchaudio")
fi
uv pip install --python runtime/tts/bin/python --overrides <(printf '%s\n' "${overrides[@]}") soundfile "setuptools<81" \
  "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox@$chatterbox"
runtime/tts/bin/python -c "import chatterbox.mtl_tts, soundfile, torch; print('Chatterbox ready, CUDA:', torch.cuda.is_available())"
# ComfyUI switches its fast int8 kernels off below CUDA 13. Upgrade a copy of its environment, never the original.
# Remove runtime/comfy-venv to make a fresh copy after updating ComfyUI.
cuda13() { runtime/comfy-venv/bin/python -c "import torch, sys; sys.exit(int(torch.version.cuda.split('.')[0]) < 13)" 2>/dev/null; }
if [[ -x $comfy_python ]] && ! cuda13; then
  [[ -d runtime/comfy-venv ]] || cp -a --reflink=auto "$(dirname "$(dirname "$comfy_python")")" runtime/comfy-venv
  UV_HTTP_TIMEOUT=900 uv pip install --python runtime/comfy-venv/bin/python --index https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match "torch==2.11.0+cu130" "torchvision==0.26.0+cu130" "torchaudio==2.11.0+cu130"
fi
echo "Setup complete. Next: ./anime doctor --graphs"
