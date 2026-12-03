#!/usr/bin/env bash
# Get the emg2pose Python env on a Colab VM (CPU or GPU) without reinstalling every session.
#
#   bash /content/drive/MyDrive/it/fpt/work/code/emg2pose/colab/setup_env.sh [--rebuild]
#   source /content/venvs/emg2pose/bin/activate
#
# The venv (+ its uv-managed Python 3.10) is cached on Drive as one tarball in
#   /content/drive/MyDrive/it/fpt/data/venvs/
# and unpacked to local disk (/content/venvs) on each new VM: fast imports, no reinstall.
# It is rebuilt only if colab/requirements.txt changes (or --rebuild is passed).
# torch==2.3.1 from PyPI bundles CUDA 12.1, so a venv built on a CPU VM also works on L4.
set -euo pipefail

# Without our Drive (another account's Colab): REPO=<checkout> CACHE= bash ... (builds, no env tarball)
REPO=${REPO:-/content/drive/MyDrive/it/fpt/work/code/emg2pose}
CACHE=${CACHE-/content/drive/MyDrive/it/fpt/data/venvs}
NAME=emg2pose
ROOT=/content/venvs                    # local disk
VENV=$ROOT/$NAME
export UV_PYTHON_INSTALL_DIR=$ROOT/.python   # keep the interpreter inside the cached tree
REQ=$REPO/colab/requirements.txt
HASH=$(sha256sum "$REQ" | cut -c1-16)
TAR=$CACHE/$NAME-$HASH.tar.gz

command -v uv >/dev/null || pip install -q uv
command -v ffmpeg >/dev/null || (apt-get -qq update && apt-get -qq install -y ffmpeg >/dev/null)
mkdir -p "$ROOT" ${CACHE:+"$CACHE"}

check() { "$VENV/bin/python" -c "import torch, emg2pose, pytorch_lightning as pl; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| pl', pl.__version__)"; }

if [ "${1:-}" != "--rebuild" ]; then
  if [ -f "$ROOT/.hash" ] && [ "$(cat "$ROOT/.hash")" = "$HASH" ] && check 2>/dev/null; then
    echo "Env already present on this VM."; exit 0
  fi
  if [ -n "$CACHE" ] && [ -f "$TAR" ]; then
    echo "Restoring env from $TAR ..."
    rm -rf "$VENV" "$UV_PYTHON_INSTALL_DIR"
    tar -I pigz -xf "$TAR" -C "$ROOT"
    echo "$HASH" > "$ROOT/.hash"
    check && echo "Activate with: source $VENV/bin/activate" && exit 0
    echo "Restored env is broken; rebuilding."
  fi
fi

echo "Building env (requirements hash $HASH) ..."
rm -rf "$VENV" "$UV_PYTHON_INSTALL_DIR"
uv python install -q 3.10
uv venv -q --python 3.10 "$VENV"
uv pip install -q --python "$VENV/bin/python" -r "$REQ"
uv pip install -q --python "$VENV/bin/python" -e "$REPO" -e "$REPO/emg2pose/UmeTrack"
check
echo "$HASH" > "$ROOT/.hash"

[ -z "$CACHE" ] && { echo "Activate with: source $VENV/bin/activate"; exit 0; }
echo "Saving env to $TAR ..."
tar -I pigz -cf "$TAR.part" -C "$ROOT" "$NAME" .python
mv "$TAR.part" "$TAR"
find "$CACHE" -maxdepth 1 -name "$NAME-*.tar.gz" ! -name "$(basename "$TAR")" -delete
echo "Activate with: source $VENV/bin/activate"
