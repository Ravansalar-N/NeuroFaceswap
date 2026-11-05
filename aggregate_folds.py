"""Aggregate per-fold dumps from compare_swap.py --dump.
python aggregate_folds.py dump_fold0.csv dump_fold1.csv ... [--B 2000]
Per-fold AUC (scores are only comparable within a fold), then mean over folds.
CI: bootstrap over subjects within each fold, re-average over folds.
"""
import sys, argparse, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--B", type=int, default=2000)
a = ap.parse_args()
D = pd.concat([pd.read_csv(p).assign(fold=i) for i, p in enumerate(a.files)], ignore_index=True)
assert not D.duplicated(["fam", "subject"]).any(), "subject appears in more than one fold"
rg = np.random.RandomState(0)

def auc(y, s): return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan

def fold_metrics(g):
    y = g["label"].values
    ar, as_ = auc(y, g["real"].values), auc(y, g["swap"].values)
    return np.array([ar, as_, as_ - ar, spearmanr(g["real"], g["swap"])[0],
                     g["score_bias"].mean(), g["feat_bias"].mean()])

names = ["auc_real", "auc_swap", "auc_delta", "subj_spearman", "score_bias", "feat_bias"]
rows = []
for fam, G in D.groupby("fam"):
    folds = [g.reset_index(drop=True) for _, g in G.groupby("fold")]
    pt = np.nanmean([fold_metrics(g) for g in folds], 0)
    bs = []
    for _ in range(a.B):
        bs.append(np.nanmean([fold_metrics(g.iloc[rg.randint(0, len(g), len(g))]) for g in folds], 0))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], 0)
    r = {"fam": fam, "n_subj": len(G), "n_PD": int(G["label"].sum())}
    for k, n in enumerate(names): r[n] = f"{pt[k]:.3f} [{lo[k]:.2f},{hi[k]:.2f}]"
    rows.append(r)
R = pd.DataFrame(rows).set_index("fam")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(R.to_string()); R.to_csv("aggregate_summary.csv")
