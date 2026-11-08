"""Aggregate per-fold dumps from compare_swap.py --dump.

Input:  one or more CSV dumps, a glob pattern, or a directory of dumps.
Output: path of the summary CSV (default: aggregate_summary.csv).

Examples:
    python aggregate_folds.py -i dump_fold1.csv dump_fold2.csv -o agg.csv
    python aggregate_folds.py -i "dumps/dump_fold*.csv" -o results/agg.csv
    python aggregate_folds.py -i dumps/ -o results/agg.csv --B 2000

Per-fold AUC (scores are only comparable within a fold), then mean over folds.
CI: bootstrap over subjects within each fold, re-average over folds.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def expand_inputs(paths):
    """Turn dirs, globs and plain paths into a unique, ordered file list."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            hits = sorted(glob.glob(os.path.join(p, "dump*.csv"))) or sorted(
                glob.glob(os.path.join(p, "*.csv"))
            )
            if not hits:
                raise SystemExit(f"no CSV files found in directory: {p}")
            files.extend(hits)
        elif os.path.isfile(p):
            files.append(p)
        else:
            hits = sorted(glob.glob(p))
            if not hits:
                raise SystemExit(f"input not found (no file or glob match): {p}")
            files.extend(hits)
    uniq = list(dict.fromkeys(files))
    if not uniq:
        raise SystemExit("no input files given")
    return uniq


def parse_args():
    ap = argparse.ArgumentParser(
        description="Aggregate per-fold subject dumps into a summary table."
    )
    ap.add_argument(
        "-i", "--input", nargs="+", required=True,
        help="dump CSVs, glob patterns, or a directory containing them",
    )
    ap.add_argument(
        "-o", "--output", default="aggregate_summary.csv",
        help="path of the output summary CSV (default: aggregate_summary.csv)",
    )
    ap.add_argument("--B", type=int, default=2000, help="bootstrap iterations")
    return ap.parse_args()


def main():
    a = parse_args()
    files = expand_inputs(a.input)

    frames = []
    for i, p in enumerate(files):
        F = pd.read_csv(p)
        if "fold" in F.columns:
            F = F.drop(columns="fold")
        frames.append(F.assign(fold=i))
    D = pd.concat(frames, ignore_index=True)
    assert not D.duplicated(["fam", "subject"]).any(), "subject appears in more than one fold"
    rg = np.random.RandomState(0)

    def auc(y, s):
        return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan

    def fold_metrics(g):
        y = g["label"].values
        ar, as_ = auc(y, g["real"].values), auc(y, g["swap"].values)
        return np.array([
            ar, as_, as_ - ar, spearmanr(g["real"], g["swap"])[0],
            g["score_bias"].mean(), g["feat_bias"].mean(),
        ])

    names = ["auc_real", "auc_swap", "auc_delta", "subj_spearman", "score_bias", "feat_bias"]
    rows = []
    for fam, G in D.groupby("fam"):
        folds = [g.reset_index(drop=True) for _, g in G.groupby("fold")]
        pt = np.nanmean([fold_metrics(g) for g in folds], 0)
        bs = [
            np.nanmean([fold_metrics(g.iloc[rg.randint(0, len(g), len(g))]) for g in folds], 0)
            for _ in range(a.B)
        ]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], 0)
        r = {"fam": fam, "n_subj": len(G), "n_PD": int(G["label"].sum())}
        for k, n in enumerate(names):
            r[n] = f"{pt[k]:.3f} [{lo[k]:.2f},{hi[k]:.2f}]"
        rows.append(r)

    R = pd.DataFrame(rows).set_index("fam")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(R.to_string())

    out_dir = os.path.dirname(os.path.abspath(a.output))
    os.makedirs(out_dir, exist_ok=True)
    R.to_csv(a.output)
    print(f"\nwrote {a.output} (from {len(files)} fold file(s))")


if __name__ == "__main__":
    main()
