#!/bin/bash
set -x
cd ~/dyn-train
python3 -m venv venv || exit 1
V=~/dyn-train/venv/bin
timeout 600 $V/pip install -q --upgrade pip
timeout 1200 $V/pip install -q torch --index-url https://download.pytorch.org/whl/cu128
timeout 900 $V/pip install -q numpy mujoco gymnasium matplotlib pillow
timeout 900 $V/pip install -q "jax[cuda12]" mujoco-mjx
$V/python -c "import torch,jax;print(torch.__version__,torch.cuda.is_available(),jax.devices())"
echo DONE
