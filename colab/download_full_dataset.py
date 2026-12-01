"""Resumable streaming download + extraction of the full emg2pose dataset (431 GiB) to Drive.

The tar is never stored: it is streamed over HTTP and each member is written directly to
DEST. After every member, the byte offset of the next tar header is saved to STATE, so a
restart (e.g. after a Colab disconnect) resumes with an HTTP Range request from there.

Usage (run in background on Colab):
    nohup python3 -u download_full_dataset.py >> $DATA/.emg2pose_data.download.log 2>&1 &
"""

import json
import os
import shutil
import tarfile
import time
import urllib.request

URL = "https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_dataset.tar"
DATA = "/content/drive/MyDrive/it/fpt/work/data/datasets"
DEST = DATA  # tar top-level dir is emg2pose_data/ -> datasets/emg2pose_data
STATE = os.path.join(DATA, ".emg2pose_data.download_state.json")
BLOCK = 512


def load_offset() -> int:
    try:
        with open(STATE) as f:
            return json.load(f)["offset"]
    except FileNotFoundError:
        return 0


def save_offset(offset: int, n_files: int) -> None:
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"offset": offset, "files": n_files, "time": time.time()}, f)
    os.replace(tmp, STATE)


def total_size() -> int:
    req = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def run_once(start: int, total: int) -> int:
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-"})
    n_files = 0
    t0, b0 = time.time(), start
    with urllib.request.urlopen(req, timeout=120) as resp:
        tf = tarfile.open(fileobj=resp, mode="r|")
        for m in tf:
            next_off = start + m.offset_data + ((m.size + BLOCK - 1) // BLOCK) * BLOCK
            path = os.path.normpath(os.path.join(DEST, m.name))
            if not path.startswith(DEST + os.sep):
                raise RuntimeError(f"unsafe path in tar: {m.name}")
            if m.isdir():
                os.makedirs(path, exist_ok=True)
            elif m.isfile():
                os.makedirs(os.path.dirname(path), exist_ok=True)
                if not (os.path.exists(path) and os.path.getsize(path) == m.size):
                    tmp = path + ".part"
                    with tf.extractfile(m) as src, open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst, 8 << 20)
                    os.replace(tmp, path)
                n_files += 1
            save_offset(next_off, n_files)
            if n_files % 50 == 0 and m.isfile():
                rate = (next_off - b0) / max(time.time() - t0, 1e-6) / 2**20
                eta_h = (total - next_off) / max(rate * 2**20, 1) / 3600
                print(f"{time.strftime('%H:%M:%S')} {next_off/2**30:.1f}/{total/2**30:.1f} GiB "
                      f"({100*next_off/total:.1f}%) {rate:.0f} MiB/s ETA {eta_h:.1f} h", flush=True)
    return load_offset()


def main() -> None:
    os.makedirs(DEST, exist_ok=True)
    total = total_size()
    while True:
        off = load_offset()
        if off >= total - 2 * BLOCK * 10:  # only end-of-archive padding left
            print("DONE", flush=True)
            return
        print(f"starting at offset {off} / {total}", flush=True)
        try:
            run_once(off, total)
        except Exception as e:  # network hiccup etc. -> resume from last saved member
            print(f"error: {e!r}; retrying in 30s", flush=True)
            time.sleep(30)


if __name__ == "__main__":
    main()
