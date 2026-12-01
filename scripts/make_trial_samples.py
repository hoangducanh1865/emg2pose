"""Export a few small, viewable trial samples from an emg2pose dataset folder.

For each selected recording it writes, into OUT/<dataset_name>/:
  <id>.hdf5        5 s snippet in the original format (group "emg2pose", dataset "timeseries", same attrs)
  <id>_signals.png 16-ch EMG + 20 joint angles over the snippet (IK-failure spans shaded)
  <id>_hand.png    hand mesh (forward kinematics of the joint angles) at 4 instants
plus README.md describing the dataset and showing every sample.

Usage:
  python scripts/make_trial_samples.py <dataset_dir> <out_root> [--n 4] [--seconds 5]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from emg2pose.data import Emg2PoseSessionData as S


def pick_recordings(meta: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Diverse picks: cycle over (split, generalization) groups, prefer unseen stages/sides."""
    meta = meta.sample(frac=1.0, random_state=seed)
    groups = [g for _, g in meta.groupby(["split", "generalization"])]
    picks, stages = [], set()
    i = 0
    while len(picks) < n and any(len(g) for g in groups):
        g = groups[i % len(groups)]
        i += 1
        if not len(g):
            continue
        fresh = g[~g.stage.isin(stages)]
        row = (fresh if len(fresh) else g).iloc[0]
        groups[(i - 1) % len(groups)] = g.drop(row.name)
        picks.append(row)
        stages.add(row.stage)
    return pd.DataFrame(picks)


def best_window(ok: np.ndarray, win: int) -> int:
    """Start index of the window with the most IK-valid samples (ties -> nearest centre)."""
    c = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
    starts = np.arange(0, len(ok) - win + 1, win // 4)
    score = c[starts + win] - c[starts]
    centre = (len(ok) - win) // 2
    return int(starts[np.lexsort((np.abs(starts - centre), -score))[0]])


def autocrop(img: np.ndarray, pad: int = 10) -> np.ndarray:
    """Trim the near-white margin plotly leaves around the hand mesh."""
    rgb = img[..., :3].astype(int)
    ys, xs = np.nonzero((rgb < 245).any(-1))
    if not len(ys):
        return img
    return img[max(ys.min() - pad, 0) : ys.max() + pad, max(xs.min() - pad, 0) : xs.max() + pad]


def spans(mask: np.ndarray):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))


def export(dataset_dir: Path, out_root: Path, n: int, seconds: float, note: str = "") -> None:
    from emg2pose import visualization as vis  # heavy import (plotly/UmeTrack)

    name = dataset_dir.name
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(dataset_dir / "metadata.csv")
    present = {p.stem for p in dataset_dir.glob("*.hdf5")}
    avail = meta[meta.filename.isin(present)]
    picks = pick_recordings(avail, n)

    rows = []
    for k, (_, r) in enumerate(picks.iterrows()):
        sid = f"sample{k + 1}_{r.split}_{r.side}"
        with S(dataset_dir / f"{r.filename}.hdf5") as s:
            fs = float(s.metadata[S.SAMPLE_RATE])
            win = int(seconds * fs)
            ok = np.asarray(s.no_ik_failure)
            a = best_window(ok, win)
            x = s[a : a + win]
            attrs = dict(s.metadata)
            n_total, dur_total = len(s), float(s.timestamps[-1] - s.timestamps[0])

        # 1) snippet in original format
        with h5py.File(out / f"{sid}.hdf5", "w") as f:
            g = f.create_group(S.HDF5_GROUP)
            g.create_dataset(S.TIMESERIES, data=x)
            for key, v in attrs.items():
                g.attrs[key] = v
            g.attrs["snippet_start_index"] = a
            g.attrs["snippet_source_file"] = f"{r.filename}.hdf5"

        t = x[S.TIMESTAMPS] - x[S.TIMESTAMPS][0]
        emg, ja, okw = x[S.EMG], x[S.JOINT_ANGLES], ok[a : a + win]

        # 2) signals figure
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True,
                                       gridspec_kw={"height_ratios": [1.3, 1]})
        step = 4 * np.percentile(np.abs(emg), 99) + 1e-9
        for ch in range(emg.shape[1]):
            ax1.plot(t, emg[:, ch] + ch * step, lw=0.4, color="0.2")
        ax1.set_yticks(np.arange(emg.shape[1]) * step, [f"ch{c}" for c in range(emg.shape[1])], fontsize=7)
        ax1.set_title(f"sEMG, 16 channels @ {fs:.0f} Hz (high-pass filtered, offset per channel)")
        ax2.plot(t, ja, lw=0.8)
        ax2.set_ylabel("joint angle (rad)")
        ax2.set_xlabel("time in snippet (s)")
        ax2.set_title("20 hand joint angles (motion-capture IK ground truth)")
        for s0, s1 in spans(~okw):
            for ax in (ax1, ax2):
                ax.axvspan(t[s0], t[min(s1, len(t) - 1)], color="red", alpha=0.12, lw=0)
        fig.suptitle(f"{name} | {sid} | stage={r.stage} | user={r.user}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{sid}_signals.png", dpi=110)
        plt.close(fig)

        # 3) hand mesh at 4 instants (only IK-valid frames)
        valid = np.flatnonzero(okw)
        idx = valid[np.linspace(0, len(valid) - 1, 4).astype(int)] if len(valid) else []
        imgs = [autocrop(vis.fig_to_array(vis.plot_hand_mesh(ja[i], auto_range=False))) for i in idx]
        if imgs:
            fig, axs = plt.subplots(1, len(imgs), figsize=(3.2 * len(imgs), 3.4))
            for ax, im, i in zip(np.atleast_1d(axs), imgs, idx):
                ax.imshow(im)
                ax.set_title(f"t = {t[i]:.2f} s", fontsize=9)
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(out / f"{sid}_hand.png", dpi=110)
            plt.close(fig)

        rows.append(dict(id=sid, file=r.filename, split=r.split, generalization=r.generalization,
                         stage=r.stage, side=r.side, moving_hand=r.moving_hand, user=r.user,
                         n_samples=n_total, duration_s=round(dur_total, 1),
                         ik_valid_in_snippet=f"{100 * okw.mean():.0f}%", has_hand=bool(imgs)))
        print("wrote", sid, flush=True)

    write_readme(out, name, meta, avail, present, rows, seconds, dataset_dir, note)


def write_readme(out, name, meta, avail, present, rows, seconds, dataset_dir, note=""):
    size_gb = sum(os.path.getsize(dataset_dir / f"{p}.hdf5") for p in present) / 2**30
    vc = lambda c: ", ".join(f"{k}: {v}" for k, v in avail[c].value_counts().items())
    L = [f"# Trial samples: `{name}`", "",
         f"Source folder: `work/data/datasets/{name}` (on Drive: `MyDrive/it/fpt/work/data/datasets/{name}`).", "",
         "## Dataset at a glance", "",
         f"- Recordings (HDF5 files) present: **{len(present)}** of {len(meta)} listed in `metadata.csv` ({size_gb:.1f} GiB on disk)",
         f"- Users: {avail.user.nunique()} | sessions: {avail.session.nunique()} | stages (gesture types): {avail.stage.nunique()}",
         f"- Split: {vc('split')}",
         f"- Generalization type: {vc('generalization')}",
         f"- Side: {vc('side')}",
         "",
         *([f"> **Note:** {note}", ""] if note else []),
         "Each HDF5 file is one ~1-min recording of one wrist: group `emg2pose`, compound dataset `timeseries` with fields",
         "`time` (s), `emg` (16 ch, 2 kHz, high-pass filtered) and `joint_angles` (20 angles, rad); metadata in the group attrs.",
         "", "## Samples", "",
         f"Each sample is a {seconds:g} s window, chosen to have the fewest inverse-kinematics (IK) failures; "
         "red shading in the plots marks IK-failure spans (ground truth unreliable there).", "",
         "| id | split | generalization | stage | side | moving hand | user | recording length | IK-valid in snippet |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['id']} | {r['split']} | {r['generalization']} | {r['stage']} | {r['side']} | "
                 f"{r['moving_hand']} | {r['user']} | {r['duration_s']} s | {r['ik_valid_in_snippet']} |")
    for r in rows:
        L += ["", f"### {r['id']}", "", f"Source file: `{r['file']}.hdf5`, snippet: [`{r['id']}.hdf5`]({r['id']}.hdf5)", "",
              f"![{r['id']} signals]({r['id']}_signals.png)", ""]
        if r["has_hand"]:
            L += [f"![{r['id']} hand]({r['id']}_hand.png)", ""]
    L += ["## Loading a snippet", "", "```python",
          "from emg2pose.data import Emg2PoseSessionData",
          f"with Emg2PoseSessionData(\"{rows[0]['id']}.hdf5\") as s:",
          "    x = s[:]                 # structured array: x['emg'] (T,16), x['joint_angles'] (T,20), x['time'] (T,)",
          "    print(s.metadata)", "```", ""]
    (out / "README.md").write_text("\n".join(L))
    (out / "samples.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset_dir", type=Path)
    p.add_argument("out_root", type=Path)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--note", default="", help="free-text note shown in the README")
    a = p.parse_args()
    export(a.dataset_dir.resolve(), a.out_root, a.n, a.seconds, a.note)
