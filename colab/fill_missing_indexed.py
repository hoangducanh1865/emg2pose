"""Faster fill of missing emg2pose_data files: index the tar headers with small Range requests, then fetch only
the missing members, several in parallel, each with its own Range request.

A sequential pass over the 431 GiB tar is limited to ~36-43 MiB/s from S3 (3+ h per pass). Walking the ~25k tar
headers (512 B each, one keep-alive request per header) takes minutes; the missing files are then fetched directly.

Index: <datasets>/.emg2pose_data.tar_index.json  (name -> [data_offset, size]); built once, reused.
Usage:  python3 -u colab/fill_missing_indexed.py --splits test [--workers 4 --mib_s 60]
Only one filler may write at a time (no other fill_missing*.py running), or .part files can collide.
"""

import argparse
import http.client
import json
import os
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HOST, PATH = "fb-ctrl-oss.s3.amazonaws.com", "/emg2pose/emg2pose_dataset.tar"
DATASETS = "/content/drive/MyDrive/it/fpt/work/data/datasets"
BLOCK = 512


class Ranger:
    """Keep-alive HTTPS connection for Range reads (reconnects on error)."""

    def __init__(self):
        self.c = None

    def get(self, start: int, n: int) -> bytes:
        for attempt in range(8):
            try:
                if self.c is None:
                    self.c = http.client.HTTPSConnection(HOST, timeout=60)
                self.c.request("GET", PATH, headers={"Range": f"bytes={start}-{start + n - 1}"})
                r = self.c.getresponse()
                data = r.read()
                if r.status != 206 or len(data) != n:
                    raise IOError(f"status {r.status}, {len(data)} of {n} bytes")
                return data
            except Exception as e:  # noqa: BLE001
                self.c = None
                time.sleep(min(2**attempt, 30))
                last = e
        raise IOError(f"range {start}+{n} failed: {last!r}")


def pad(n: int) -> int:
    return (n + BLOCK - 1) // BLOCK * BLOCK


def build_index(path: str) -> dict:
    if os.path.exists(path):
        return json.load(open(path))
    rg, off, idx, long_name, t0 = Ranger(), 0, {}, None, time.time()
    while True:
        buf = rg.get(off, BLOCK)
        if buf == b"\0" * BLOCK:
            break
        ti = tarfile.TarInfo.frombuf(buf, "utf-8", "surrogateescape")
        data_off = off + BLOCK
        if ti.type in (tarfile.GNUTYPE_LONGNAME, tarfile.XHDTYPE):
            raw = rg.get(data_off, ti.size)
            if ti.type == tarfile.GNUTYPE_LONGNAME:
                long_name = raw.rstrip(b"\0").decode()
            else:  # pax: records "len key=value\n"
                for rec in raw.decode("utf-8", "replace").split("\n"):
                    if " path=" in rec:
                        long_name = rec.split(" path=", 1)[1]
            off = data_off + pad(ti.size)
            continue
        name = long_name or ti.name
        long_name = None
        if ti.isfile():
            idx[os.path.basename(name)] = [data_off, ti.size]
        off = data_off + pad(ti.size)
        if len(idx) % 1000 == 0 and ti.isfile():
            print(f"{time.strftime('%H:%M:%S')} indexed {len(idx)} files, {off / 2**30:.1f} GiB "
                  f"({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)  # fresh VM: <datasets> may not exist yet
    json.dump(idx, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print(f"index: {len(idx)} files", flush=True)
    return idx


class Throttle:
    """Shared write budget across worker threads (Drive upload speed)."""

    def __init__(self, mib_s: float):
        self.rate, self.lock, self.t0, self.n = mib_s * 2**20, threading.Lock(), time.time(), 0

    def take(self, nbytes: int):
        with self.lock:
            self.n += nbytes
            ahead = self.n / self.rate - (time.time() - self.t0)
        if ahead > 0:
            time.sleep(ahead)


def fetch(name: str, off: int, size: int, dest: str, thr: Throttle) -> int:
    path = os.path.join(dest, name)
    tmp = path + ".part"
    rg, chunk, done = Ranger(), 32 << 20, 0
    with open(tmp, "wb") as f:
        while done < size:
            n = min(chunk, size - done)
            f.write(rg.get(off + done, n))
            done += n
            thr.take(n)
    if os.path.getsize(tmp) != size:
        raise IOError(f"{name}: wrote {os.path.getsize(tmp)} of {size}")
    os.replace(tmp, path)
    return size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="test", help="comma list of metadata splits, or 'all'")
    ap.add_argument("--datasets", default=DATASETS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mib_s", type=float, default=60.0, help="total write throttle")
    ap.add_argument("--index_only", action="store_true", help="build the index and stop (safe next to a filler)")
    args = ap.parse_args()
    if args.datasets.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise SystemExit("Google Drive is not mounted at /content/drive")
    dest = os.path.join(args.datasets, "emg2pose_data")
    idx = build_index(os.path.join(args.datasets, ".emg2pose_data.tar_index.json"))
    if args.index_only:
        return
    meta = pd.read_csv(os.path.join(dest, "metadata.csv"))
    if args.splits != "all":
        meta = meta[meta.split.isin(args.splits.split(","))]
    have = {f: os.path.getsize(os.path.join(dest, f)) for f in os.listdir(dest) if f.endswith(".hdf5")}
    todo = [(f, *idx[f]) for f in meta.filename + ".hdf5" if f in idx and have.get(f) != idx[f][1]]
    absent = [f for f in meta.filename + ".hdf5" if f not in idx]
    gib = sum(s for _, _, s in todo) / 2**30
    print(f"{args.splits}: {len(meta)} files, {len(todo)} missing/truncated ({gib:.1f} GiB), "
          f"{len(absent)} not in tar", flush=True)
    thr, t0, done, nbytes = Throttle(args.mib_s), time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, f, o, s, dest, thr): f for f, o, s in todo}
        for fut in futs:
            nbytes += fut.result()
            done += 1
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"{time.strftime('%H:%M:%S')} {done}/{len(todo)} files, {nbytes / 2**30:.1f}/{gib:.1f} GiB, "
                      f"{nbytes / 2**20 / max(el, 1):.0f} MiB/s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
