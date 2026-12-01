"""Trial samples for the extra sEMG gesture datasets (NinaPro DB5, UCI EMG gestures, EMG-EPN-612).

Writes OUT/<dataset_name>/ with small native-format snippets, plots and a README.md
(same idea as make_trial_samples.py for emg2pose).

Usage:
  python scripts/make_trial_samples_emg.py <datasets_root> <out_root> [ninapro_db5 uci_emg epn612]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio

RNG = np.random.default_rng(0)


# ----------------------------------------------------------------------------- helpers
def stacked(ax, t, x, title, unit="a.u."):
    step = 4 * np.percentile(np.abs(x), 99) + 1e-12
    for c in range(x.shape[1]):
        ax.plot(t, x[:, c] + c * step, lw=0.5, color="0.2")
    ax.set_yticks(np.arange(x.shape[1]) * step, [f"ch{c + 1}" for c in range(x.shape[1])], fontsize=7)
    ax.set_title(f"{title} (offset per channel, {unit})", fontsize=10)


def shade(ax, t, mask, color="tab:orange", alpha=0.18):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=color, alpha=alpha, lw=0)


def md_table(rows, cols):
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    L += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return L


def folder_size(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20


# ----------------------------------------------------------------------------- NinaPro DB5
def ninapro_db5(root: Path, out: Path):
    src = root / "ninapro_db5"
    files = sorted(src.glob("s*/S*_E*_A1.mat"), key=lambda p: (int(p.parent.name[1:]), p.name))
    # dataset overview from every file (small: ~200 MB total)
    over = []
    for f in files:
        m = sio.loadmat(f, variable_names=["restimulus", "frequency", "subject", "exercise"])
        lab = m["restimulus"].ravel()
        over.append(dict(file=f"{f.parent.name}/{f.name}", subject=int(m["subject"][0, 0]),
                         exercise_in_file=int(m["exercise"][0, 0]), samples=len(lab),
                         minutes=round(len(lab) / float(m["frequency"][0, 0]) / 60, 1),
                         n_movements=len(np.unique(lab[lab > 0]))))
    ov = pd.DataFrame(over)

    rows = []
    picks = [(1, "E1"), (4, "E2"), (8, "E3")]  # one file per exercise, different subjects
    for k, (subj, ex) in enumerate(picks):
        f = src / f"s{subj}" / f"S{subj}_{ex}_A1.mat"
        m = sio.loadmat(f)
        fs = float(m["frequency"][0, 0])
        lab, rep = m["restimulus"].ravel(), m["rerepetition"].ravel()
        moves = np.unique(lab[lab > 0])
        mv = int(moves[len(moves) // 2])  # a movement from the middle of the exercise
        idx = np.flatnonzero((lab == mv) & (rep == 1))
        a, b = max(idx[0] - int(1.5 * fs), 0), min(idx[-1] + int(1.5 * fs), len(lab))
        sl = slice(a, b)
        sid = f"sample{k + 1}_s{subj}_{ex}_mov{mv}"
        snip = {key: (v[sl] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == len(lab) else v)
                for key, v in m.items() if not key.startswith("__")}
        snip["snippet_start_index"] = a
        sio.savemat(out / f"{sid}.mat", snip, do_compression=True)

        t = np.arange(b - a) / fs
        fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [2, 1.2, 0.5]})
        stacked(axs[0], t, m["emg"][sl], "sEMG, 16 ch (2x Myo) @ 200 Hz")
        axs[1].plot(t, m["glove"][sl], lw=0.8)
        axs[1].set_title("CyberGlove, 22 sensors (raw, uncalibrated)", fontsize=10)
        axs[2].step(t, lab[sl], where="post", color="tab:red", label="restimulus (movement id)")
        axs[2].step(t, rep[sl], where="post", color="tab:blue", label="rerepetition")
        axs[2].legend(fontsize=7, loc="upper right")
        axs[2].set_xlabel("time in snippet (s)")
        for ax in axs[:2]:
            shade(ax, t, lab[sl] == mv)
        fig.suptitle(f"NinaPro DB5 | {sid} | subject {subj}, {ex}, movement {mv}, repetition 1", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{sid}.png", dpi=110)
        plt.close(fig)
        rows.append(dict(id=sid, file=f"s{subj}/{f.name}", subject=subj, exercise=ex, movement=mv,
                         snippet_s=round((b - a) / fs, 1)))

    L = ["# Trial samples: `ninapro_db5`", "",
         "NinaPro DB5 (Pizzolato et al., PLoS ONE 2017), preprocessed release from "
         "<https://ninapro.hevs.ch/files/DB5_Preproc/>; guidelines: <https://ninapro.hevs.ch/instructions/DB5.html>.", "",
         "## Dataset at a glance", "",
         f"- Subjects: **{ov.subject.nunique()}** (intact), files: {len(ov)} (`sN/SN_E{{1,2,3}}_A1.mat`), {folder_size(src):.0f} MiB",
         f"- Recording time: {ov.minutes.sum():.0f} min total; movements per exercise file: "
         + ", ".join(f"E{e}: {g.n_movements.iloc[0]}" for e, g in ov.assign(e=ov.file.str.extract(r'_E(\d)')[0]).groupby('e')),
         "- Signals @ 200 Hz: `emg` (16 ch, two Thalmic Myo armbands), `glove` (22-sensor CyberGlove), `acc` (3-axis); "
         "labels `stimulus`/`restimulus` (movement id, 0 = rest; `re*` = relabelled offline) and "
         "`repetition`/`rerepetition` (1-6); subject info (`age`, `gender`, `laterality`, ...)", "",
         "> **Note:** the `exercise` value stored inside a .mat does not match the E1/E2/E3 in its filename "
         "(e.g. `S1_E1_A1.mat` stores `exercise = 3`); use the filename to identify the exercise.", "",
         "## Samples", "",
         "Each snippet is one movement's first repetition with 1.5 s of rest on each side; "
         "the movement span is shaded orange. Snippets are `.mat` files with the same keys as the source.", ""]
    L += md_table(rows, ["id", "file", "subject", "exercise", "movement", "snippet_s"])
    for r in rows:
        L += ["", f"### {r['id']}", "", f"Snippet: [`{r['id']}.mat`]({r['id']}.mat)", "", f"![{r['id']}]({r['id']}.png)"]
    L += ["", "## Loading", "", "```python", "import scipy.io as sio",
          f"m = sio.loadmat(\"{rows[0]['id']}.mat\")  # m['emg'] (T,16), m['glove'] (T,22), m['restimulus'] (T,1)", "```", ""]
    (out / "README.md").write_text("\n".join(L))
    return rows


# ----------------------------------------------------------------------------- UCI EMG gestures
UCI_CLASSES = {0: "unmarked", 1: "rest", 2: "fist", 3: "wrist flexion", 4: "wrist extension",
               5: "radial deviation", 6: "ulnar deviation", 7: "extended palm"}


def uci_emg(root: Path, out: Path):
    src = root / "uci_emg" / "EMG_data_for_gestures-master"
    files = sorted(src.glob("*/*.txt"))
    dfs = {f: pd.read_csv(f, sep="\t") for f in files}
    allc = pd.concat([d["class"] for d in dfs.values()])
    dur = [d.time.iloc[-1] / 1000 for d in dfs.values()]

    rows = []
    gestures = [2, 3, 4, 5, 6, 7]
    subj_files = [f for f in files if int(f.parent.name) in (1, 9, 18, 27, 33, 36)]
    for k, cls in enumerate(gestures):
        cand = [f for f in subj_files if (dfs[f]["class"] == cls).any()] or [f for f in files if (dfs[f]["class"] == cls).any()]
        f = cand[k % len(cand)]
        d = dfs[f]
        lab = d["class"].to_numpy()
        on = np.flatnonzero(np.diff(np.concatenate([[0], (lab == cls).astype(int)])) == 1)[0]
        off = on + np.argmax(lab[on:] != cls)
        t_on, t_off = d.time.iloc[on], d.time.iloc[off - 1]
        w = d[(d.time >= t_on - 1500) & (d.time <= t_off + 1500)]
        sid = f"sample{k + 1}_subj{f.parent.name}_{UCI_CLASSES[cls].replace(' ', '_')}"
        w.to_csv(out / f"{sid}.txt", sep="\t", index=False)

        t = (w.time.to_numpy() - w.time.iloc[0]) / 1000
        fig, axs = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 0.6]})
        stacked(axs[0], t, w.filter(like="channel").to_numpy(), "sEMG, 8 ch (Myo armband), raw")
        shade(axs[0], t, w["class"].to_numpy() == cls)
        axs[1].step(t, w["class"], where="post", color="tab:red")
        axs[1].set_yticks(range(8), [UCI_CLASSES[i] for i in range(8)], fontsize=6)
        axs[1].set_xlabel("time in snippet (s)")
        fig.suptitle(f"UCI EMG gestures | {sid} | file {f.parent.name}/{f.name}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{sid}.png", dpi=110)
        plt.close(fig)
        rows.append(dict(id=sid, file=f"{f.parent.name}/{f.name}", gesture=f"{cls} ({UCI_CLASSES[cls]})",
                         gesture_s=round((t_off - t_on) / 1000, 1)))

    # one full-recording overview
    f = files[0]
    d = dfs[f]
    t = d.time.to_numpy() / 1000
    fig, axs = plt.subplots(2, 1, figsize=(14, 6), sharex=True, gridspec_kw={"height_ratios": [3, 0.8]})
    stacked(axs[0], t, d.filter(like="channel").to_numpy(), "sEMG, 8 ch, whole recording")
    axs[1].step(t, d["class"], where="post", color="tab:red")
    axs[1].set_yticks(range(8), [UCI_CLASSES[i] for i in range(8)], fontsize=6)
    axs[1].set_xlabel("time (s)")
    fig.suptitle(f"UCI EMG gestures | full recording {f.parent.name}/{f.name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "overview_full_recording.png", dpi=100)
    plt.close(fig)

    vc = allc.value_counts().sort_index()
    L = ["# Trial samples: `uci_emg`", "",
         "UCI ML Repository #481 *EMG Data for Gestures* (Lobov et al., Sensors 2018; DOI 10.24432/C5ZP5C), "
         "<https://archive.ics.uci.edu/dataset/481>.", "",
         "## Dataset at a glance", "",
         f"- Subjects: **{len({f.parent.name for f in files})}**, files: {len(files)} (two gesture series per subject), {folder_size(src.parent):.0f} MiB",
         f"- Recording length per file: {min(dur):.0f}-{max(dur):.0f} s; each gesture held ~3 s with ~3 s pauses",
         "- Columns: `time` (ms), `channel1..8` (Myo armband EMG), `class` (0 = unmarked, 1 = rest, 2 = fist, 3 = wrist flexion, "
         "4 = wrist extension, 5 = radial deviation, 6 = ulnar deviation, 7 = extended palm, not done by all subjects)",
         "- Rows per class over all files: " + ", ".join(f"{UCI_CLASSES[i]}: {n}" for i, n in vc.items()), "",
         "> **Note:** timestamps are irregular (Myo streams in packets), so resample by `time` rather than assuming a fixed rate.", "",
         "## Overview of one full recording", "", "![overview](overview_full_recording.png)", "",
         "## Samples", "",
         "One snippet per gesture class: the gesture's first occurrence in the file with 1.5 s around it "
         "(gesture span shaded orange). Snippets are tab-separated `.txt` with the source columns.", ""]
    L += md_table(rows, ["id", "file", "gesture", "gesture_s"])
    for r in rows:
        L += ["", f"### {r['id']}", "", f"Snippet: [`{r['id']}.txt`]({r['id']}.txt)", "", f"![{r['id']}]({r['id']}.png)"]
    L += ["", "## Loading", "", "```python", "import pandas as pd",
          f"d = pd.read_csv(\"{rows[0]['id']}.txt\", sep=\"\\t\")  # time, channel1..8, class", "```", ""]
    (out / "README.md").write_text("\n".join(L))
    return rows


# ----------------------------------------------------------------------------- EMG-EPN-612
def epn612(root: Path, out: Path):
    src = root / "epn612" / "EMG-EPN612 Dataset"
    tr_users = sorted(p.name for p in (src / "trainingJSON").iterdir() if p.is_dir())
    te_users = sorted(p.name for p in (src / "testingJSON").iterdir() if p.is_dir())
    user = "user1"
    f = next((src / "trainingJSON" / user).glob("*.json"))
    d = json.load(open(f))
    fs = d["generalInfo"]["samplingFrequencyInHertz"]
    samples = d["trainingSamples"]
    names = ["noGesture", "fist", "waveIn", "waveOut", "open", "pinch"]
    chosen = {}
    for g in names:
        key = next(k for k, v in samples.items() if v["gestureName"] == g)
        chosen[key] = samples[key]
    snippet = {k: d[k] for k in ("generalInfo", "userInfo")}
    snippet["trainingSamples"] = chosen
    snippet["note"] = f"Subset of trainingJSON/{user}/{f.name}: first sample of each gesture."
    (out / f"{user}_one_per_gesture.json").write_text(json.dumps(snippet))

    rows = []
    for k, (key, s) in enumerate(chosen.items()):
        emg = np.stack([s["emg"][f"ch{c}"] for c in range(1, 9)], 1).astype(float)
        t = np.arange(len(emg)) / fs
        sid = f"sample{k + 1}_{user}_{s['gestureName']}"
        fig, axs = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        stacked(axs[0], t, emg, "sEMG, 8 ch (Myo armband) @ 200 Hz")
        if "groundTruth" in s:
            shade(axs[0], t, np.asarray(s["groundTruth"][: len(t)], bool))
        acc = np.stack([s["accelerometer"][a] for a in "xyz"], 1)
        ta = np.arange(len(acc)) / 50.0
        axs[1].plot(ta, acc, lw=0.8)
        axs[1].legend(["acc x", "acc y", "acc z"], fontsize=7, loc="upper right")
        axs[1].set_title("accelerometer (~50 Hz)", fontsize=10)
        axs[1].set_xlabel("time (s)")
        fig.suptitle(f"EMG-EPN-612 | {sid} | {key}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{sid}.png", dpi=110)
        plt.close(fig)
        gt = s.get("groundTruthIndex", ["-", "-"])
        rows.append(dict(id=sid, sample_key=key, gesture=s["gestureName"],
                         gesture_span=f"{gt[0]}-{gt[1]}" if gt[0] != "-" else "none (rest)",
                         emg_len=len(emg)))

    L = ["# Trial samples: `epn612`", "",
         "EMG-EPN-612 v2.1 (Benalcázar et al., Escuela Politécnica Nacional), <https://zenodo.org/records/4421500>.", "",
         "## Dataset at a glance", "",
         f"- Users: **{len(tr_users) + len(te_users)}** = {len(tr_users)} in `trainingJSON/` + {len(te_users)} in `testingJSON/` (one JSON per user), {folder_size(src) / 1024:.1f} GiB",
         f"- Device: {d['generalInfo']['deviceModel']}, EMG 8 ch @ {fs} Hz; IMU (quaternion, gyroscope, accelerometer) at ~50 Hz (about 250 samples per 5 s)",
         f"- Each recording is {d['generalInfo']['recordingTimeInSeconds']} s; per user: "
         f"{len(d['trainingSamples'])} `trainingSamples` + {len(d['testingSamples'])} `testingSamples` (25 per gesture each)",
         f"- Gestures (`myoPredictionLabel`): {d['generalInfo']['myoPredictionLabel']}",
         "- Labelled recordings carry `gestureName`, `groundTruth` (per-EMG-sample 0/1 mask of the gesture) and `groundTruthIndex` [start, end]",
         "- `userInfo`: age, gender, handedness, arm measurements, ...", "",
         "> **Note:** for users in `testingJSON/`, the `testingSamples` have **no labels** "
         "(they are the hidden benchmark set). Every `trainingSamples` entry is labelled.", "",
         "## Samples", "",
         f"One recording per gesture from `trainingJSON/{user}`; the ground-truth gesture span is shaded orange. "
         f"All six are saved, in the original JSON structure, in [`{user}_one_per_gesture.json`]({user}_one_per_gesture.json).", ""]
    L += md_table(rows, ["id", "sample_key", "gesture", "gesture_span", "emg_len"])
    for r in rows:
        L += ["", f"### {r['id']}", "", f"![{r['id']}]({r['id']}.png)"]
    L += ["", "## Loading", "", "```python", "import json, numpy as np",
          f"d = json.load(open(\"{user}_one_per_gesture.json\"))",
          "s = d['trainingSamples']['idx_1']  # or any key",
          "emg = np.stack([s['emg'][f'ch{c}'] for c in range(1, 9)], 1)  # (T, 8)", "```", ""]
    (out / "README.md").write_text("\n".join(L))
    return rows


if __name__ == "__main__":
    root, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    for name in sys.argv[3:] or ["ninapro_db5", "uci_emg", "epn612"]:
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        rows = globals()[name](root, out)
        (out / "samples.json").write_text(json.dumps(rows, indent=2, default=str))
        print("wrote", name, len(rows), "samples", flush=True)
