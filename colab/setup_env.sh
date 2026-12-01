#!/usr/bin/env bash
# Build the emg2pose Python env on a fresh Colab VM (CPU or GPU).
# Mirrors environment.yml with uv + PyPI wheels (torch 2.3.1 PyPI wheel bundles CUDA 12.1 -> works on L4).
# Usage:  bash /content/drive/MyDrive/it/fpt/work/code/emg2pose/colab/setup_env.sh
#         source /content/venvs/emg2pose/bin/activate
set -euo pipefail

REPO=/content/drive/MyDrive/it/fpt/work/code/emg2pose
VENV=/content/venvs/emg2pose   # local disk: fast imports; recreated per VM (~1-2 min)

command -v uv >/dev/null || pip install -q uv
command -v ffmpeg >/dev/null || (apt-get -qq update && apt-get -qq install -y ffmpeg >/dev/null)

if [ ! -x "$VENV/bin/python" ]; then
  uv venv -q --python 3.10 "$VENV"
fi

uv pip install -q --python "$VENV/bin/python" \
  torch==2.3.1 pytorch-lightning==2.2.2 numpy==1.26.4 scipy==1.13.1 h5py==3.11.0 \
  unidecode==1.3.8 pandas==2.2.2 pyyaml==6.0.1 pytest==8.2.2 click==8.1.7 trio==0.25.1 \
  hydra-core==1.3.2 plotly==5.24.1 av==13.1.0 opencv-python==4.10.0.84 pillow==11.0.0 \
  kaleido==0.2.1 matplotlib==3.9.2 mediapy==1.2.2 joblib==1.4.2 nbformat==5.10.4 \
  msgpack tqdm ipykernel "setuptools<70"  # lightning 2.2 needs pkg_resources

uv pip install -q --python "$VENV/bin/python" -e "$REPO" -e "$REPO/emg2pose/UmeTrack"

"$VENV/bin/python" -c "import torch, emg2pose, pytorch_lightning as pl; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| pl', pl.__version__)"
echo "Done. Activate with: source $VENV/bin/activate"
