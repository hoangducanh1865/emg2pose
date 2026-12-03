"""Fill in emg2pose_data files that are missing (or truncated) on Drive, optionally only for some splits.

Streams the full tar (431 GiB) from S3 without storing it. Members already present with the right size are
skipped (read past at network speed); missing ones are written, throttled so DriveFS can upload them.
Progress (byte offset of the next tar header) is saved to STATE after each member, so a restart resumes there.

Usage (Colab, in background):
    python3 -u colab/fill_missing.py --splits test          # test split only (what test_analysis needs)
    python3 -u colab/fill_missing.py --splits test,val,train
"""

import argparse
import json
import os
import shutil
import tarfile
import time
import urllib.request

import pandas as pd

URL = "https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_dataset.tar"
DATASETS = "/content/drive/MyDrive/it/fpt/work/data/datasets"
BLOCK = 512


def throttled_copy(src, dst, mib_s: float) -> None:
    t0, n = time.time(), 0
    while True:
        buf = src.read(8 << 20)
        if not buf:
            return
        dst.write(buf)
        n += len(buf)
        ahead = n / (mib_s * 2**20) - (time.time() - t0)
        if ahead > 0:
            time.sleep(ahead)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="test", help="comma list of metadata splits to fill, or 'all'")
    ap.add_argument("--datasets", default=DATASETS)
    ap.add_argument("--mib_s", type=float, default=40.0, help="write throttle (Drive upload speed)")
    args = ap.parse_args()
    if args.datasets.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise SystemExit("Google Drive is not mounted at /content/drive")
    dest = os.path.join(args.datasets, "emg2pose_data")
    meta = pd.read_csv(os.path.join(dest, "metadata.csv"))
    if args.splits != "all":
        meta = meta[meta.split.isin(args.splits.split(","))]
    wanted = set(meta.filename + ".hdf5")
    state = os.path.join(args.datasets, f".emg2pose_data.fill_{args.splits.replace(',', '_')}.json")
    req = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers["Content-Length"])
    print(f"{len(wanted)} wanted files ({args.splits}); state {state}", flush=True)

    while True:
        try:
            with open(state) as f:
                st = json.load(f)
        except FileNotFoundError:
            st = {"offset": 0, "written": 0, "skipped": 0}
        if st["offset"] >= total - 20 * BLOCK:
            print("DONE", st, flush=True)
            return
        try:
            run(st, state, total, dest, wanted, args.mib_s)
        except Exception as e:  # network hiccup -> resume from the last finished member
            print(f"error: {e!r}; retrying in 30s", flush=True)
            time.sleep(30)


def run(st: dict, state: str, total: int, dest: str, wanted: set, mib_s: float) -> None:
    start = st["offset"]
    print(f"starting at {start / 2**30:.1f} GiB", flush=True)
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-"})
    t0, last = time.time(), 0.0
    with urllib.request.urlopen(req, timeout=120) as resp:
        tf = tarfile.open(fileobj=resp, mode="r|")
        for m in tf:
            st["offset"] = start + m.offset_data + ((m.size + BLOCK - 1) // BLOCK) * BLOCK
            name = os.path.basename(m.name)
            if m.isfile() and name in wanted:
                path = os.path.join(dest, name)
                if os.path.exists(path) and os.path.getsize(path) == m.size:
                    st["skipped"] += 1
                else:
                    tmp = path + ".part"
                    with tf.extractfile(m) as src, open(tmp, "wb") as dst:
                        throttled_copy(src, dst, mib_s)
                    os.replace(tmp, path)
                    st["written"] += 1
            tmp_state = state + ".tmp"
            with open(tmp_state, "w") as f:
                json.dump(st, f)
            os.replace(tmp_state, state)
            if time.time() - last > 60:
                last = time.time()
                rate = (st["offset"] - start) / max(time.time() - t0, 1e-6) / 2**20
                print(f"{time.strftime('%H:%M:%S')} {st['offset'] / 2**30:.1f}/{total / 2**30:.1f} GiB "
                      f"read at {rate:.0f} MiB/s | written {st['written']} skipped {st['skipped']}", flush=True)


if __name__ == "__main__":
    main()
