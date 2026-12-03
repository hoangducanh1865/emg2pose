"""Evaluate the released emg2pose checkpoints on the test split, as in the paper (Tables 4-5: mean over users).

Uses the repo's own EMG2PoseEvaluation (emg2pose/test_analysis.py) with conditions (generalization, user) instead of
(generalization,) only, then averages the per-user metrics within each generalization (user / stage / user_stage).
Also writes the window-weighted numbers that test_analysis.py itself reports.

Usage: python colab/eval_checkpoints.py --data_location /content/e2p_test --ckpt_dir <dir with *.ckpt> --out <dir>
       [--experiments tracking_vemg2pose regression_vemg2pose ...]
Paper, angular error (deg), user / stage / user-stage:
  regression  SensingDynamics (emg2pose) 15.5 18.8 18.7 | NeuroPose 13.2 17.2 17.5 | vemg2pose 12.2 15.2 15.8
  tracking    vemg2pose 7.7 11.2 11.0       (vemg2pose regression landmark distance 15.8 / 20.4 / 21.6 mm)
"""

import argparse
import math
import os
import time
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir

from emg2pose.test_analysis import EMG2PoseEvaluation

class Evaluation(EMG2PoseEvaluation):
    """Upstream __post_init__ reads self.data_dir (in get_corpus_df) before it sets it; set it first."""

    def __post_init__(self):
        self.data_dir = self.config.data_location
        super().__post_init__()


EXPERIMENTS = ["tracking_vemg2pose", "regression_vemg2pose", "regression_neuropose", "tracking_emg2pose",
               "regression_emg2pose"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_location", required=True)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experiments", nargs="*", default=EXPERIMENTS)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conf_dir = str(Path(__file__).resolve().parents[1] / "config")
    rows = []
    for exp in args.experiments:
        if (out / f"{exp}_per_user.csv").exists():
            print(f"{exp}: done already", flush=True)
            per_user = pd.read_csv(out / f"{exp}_per_user.csv")
        else:
            t0 = time.time()
            with initialize_config_dir(config_dir=conf_dir, version_base="1.1"):
                cfg = compose("base", overrides=[f"experiment={exp}", f"data_location={args.data_location}",
                                                 f"checkpoint={args.ckpt_dir}/{exp}.ckpt"])
            ev = Evaluation(config=cfg, checkpoint=cfg.checkpoint, conditions=["generalization", "user"],
                                    window_length=10_000, split="test", skip_ik_failures=True,
                                    batch_size=args.batch_size)
            per_user = ev.evaluate()
            per_user.to_csv(out / f"{exp}_per_user.csv", index=False)
            print(f"{exp}: {len(per_user)} (generalization, user) groups in {(time.time() - t0) / 60:.1f} min",
                  flush=True)
        num = per_user.select_dtypes("number").columns
        mean = per_user.groupby("generalization")[list(num)].mean().reset_index()
        mean.insert(0, "experiment", exp)
        mean.insert(2, "n_users", per_user.groupby("generalization").size().values)
        mean.insert(3, "angular_error_deg", mean["test_mae"] * 180 / math.pi)  # test_mae is in radians
        rows.append(mean)
        print(mean.to_string(index=False), flush=True)
    summary = pd.concat(rows)
    summary.to_csv(out / "summary_mean_over_users.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    os.environ.setdefault("HYDRA_FULL_ERROR", "1")
    main()
