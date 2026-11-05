"""Step 1: per-feature degradation of PD signal under swap (subject level, matched clips).
python feature_degradation.py
"""
import glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

def load(base):
    fs = sorted(glob.glob(base + ".csv") + glob.glob(base + "-*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
R = load("fold_features_act"); S = load("swap_features_act")
EXC = []
# EXC = ["HC-S26", "PD-S32"]
R = R[~R.subject_id.isin(EXC)].set_index("name"); S = S[~S.subject_id.isin(EXC)].set_index("name")
common = R.index.intersection(S.index)
print(f"real {len(R)}, swap {len(S)}, matched {len(common)}")
R, S = R.loc[common], S.loc[common]
F = [c for c in R.columns if c.startswith("AU_")]
sub = R.subject_id
Rm = R[F].groupby(sub).mean(); Sm = S[F].groupby(sub).mean()
y = R.groupby(sub).label.first().loc[Rm.index].values
print(len(Rm), "subjects,", y.sum(), "PD")
rng = np.random.default_rng(0); B = 500
idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
idx = [i for i in idx if 0 < y[i].sum() < len(y)]

from scipy.stats import rankdata
def auc(x, yy):
    rk = rankdata(x); n1 = yy.sum(); n0 = len(yy) - n1
    return (rk[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rows = []
for f in F:
    r, s = Rm[f].values, Sm[f].values
    d = (s - r) / (r.std(ddof=1) + 1e-12)
    try: p = wilcoxon(s, r).pvalue
    except ValueError: p = 1.0
    rho = spearmanr(r, s)[0]
    a_r, a_s = auc(r, y), auc(s, y)
    dd = [auc(s[i], y[i]) - auc(r[i], y[i]) for i in idx]
    sig_r, sig_s = abs(a_r - .5), abs(a_s - .5)
    rows.append(dict(feature=f, fam=f.split("_")[1], au=int(f.split("_")[2]), shift_sd=d.mean(), p=p,
                     rho=rho, auc_real=a_r, auc_swap=a_s, sig_real=sig_r, sig_swap=sig_s,
                     dsig=sig_s - sig_r, dauc_lo=np.percentile(dd, 2.5), dauc_hi=np.percentile(dd, 97.5)))
T = pd.DataFrame(rows)
T["q"] = multipletests(T.p, method="fdr_bh")[1]
T["informative"] = T.sig_real >= 0.15
T["bad"] = T.informative & (T.q < .05) & ((T.rho < .6) | (T.dsig < -.08))
T = T.sort_values(["bad", "sig_real"], ascending=False)
T.round(4).to_csv("feature_degradation.csv", index=False)
pd.set_option("display.width", 200)
c = ["feature", "shift_sd", "q", "rho", "auc_real", "auc_swap", "dsig"]
print("\n=== per family ===")
print(T.groupby("fam").agg(n=("q", "size"), n_sig_shift=("q", lambda x: (x < .05).sum()), med_rho=("rho", "median"),
      n_inform=("informative", "sum"), n_bad=("bad", "sum")).round(3).to_string())
print("\n=== informative (|AUC-.5|>=.15 in real) ===")
print(T[T.informative][c].round(3).to_string(index=False))
print("\n=== bad ===");print(T[T.bad][c].round(3).to_string(index=False))
