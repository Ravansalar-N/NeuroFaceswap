"""Real-vs-swap comparison, subject-aware.
python compare_swap.py --train ../UT_data/train/real_features.csv --real ../UT_data/test/real_features.csv \
   --swap s1/swap_features.csv s2/swap_features.csv [--fams lvl,std,amp,vel,act,var7] [--B 500] [--no_task_norm]

Design
 * features z-scored per task with TRAIN stats (removes task effect); constant columns dropped.
 * classifier trained on train SUBJECT MEANS; video score = decision_function; subject score = mean over videos.
 * video-level: feat_icc, feat_bias_sd (train SD units), score_spearman (real vs swap, same video)
 * subject-level: subj_spearman (16 subjects), subj_auc_real, subj_auc_swap
 * CIs: cluster bootstrap over SUBJECTS (same resample for all seeds, metric averaged over seeds)
 * floors (real only, no 2nd video needed):
     split-half: subject score from random half of videos vs the other half (subj_spearman, raw and Spearman-Brown)
     cross-task: video vs another video of the same subject/different task (feat_icc, score_spearman)
   Interpretation: split-half ~ reliability ceiling; cross-task = "how similar is ANY video of this person" (weak reference).
"""
import argparse, warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--train", nargs="+", required=True); ap.add_argument("--real", required=True)
ap.add_argument("--swap", nargs="+", required=True)
ap.add_argument("--fams", default="lvl,std,amp,vel,act,var7")
ap.add_argument("--C", type=float, default=0.1); ap.add_argument("--B", type=int, default=500)
ap.add_argument("--dump", default=None, help="csv path: per-subject scores for aggregation")
ap.add_argument("--contrib", default=None, help="csv path: per-feature decomposition of score_bias")
ap.add_argument("--no_task_norm", action="store_true"); ap.add_argument("--out", default="compare_swap_summary.csv")
a = ap.parse_args()
KEY, SUB, TASK = "name", "subject_id", "task"
rg = np.random.RandomState(0)

train = pd.concat([pd.read_csv(p) for p in a.train], ignore_index=True)
assert not train[KEY].duplicated().any(), "duplicate video names in --train"
real = pd.read_csv(a.real)
swaps = [pd.read_csv(p) for p in a.swap]
# keep only videos present in real and in all swaps
names = set(real[KEY])
for s in swaps: names &= set(s[KEY])
real = real[real[KEY].isin(names)].sort_values(KEY).reset_index(drop=True)
swaps = [s[s[KEY].isin(names)].sort_values(KEY).reset_index(drop=True) for s in swaps]
for s in swaps: assert (s[KEY].values == real[KEY].values).all()
print(f"paired videos: {len(real)}, subjects: {real[SUB].nunique()}, seeds: {len(swaps)}")

def fcols(df, f): return [c for c in df.columns if c.startswith(f"AU_{f}_")]

def zscore(df, F):
    X = df[F].values.astype(float)
    gmu, gsd = np.nanmean(train[F].values.astype(float), 0), np.nanstd(train[F].values.astype(float), 0, ddof=1)
    gsd = np.where(~np.isfinite(gsd) | (gsd < 1e-8), 1.0, gsd)
    if a.no_task_norm:
        Z = (X - gmu) / gsd
    else:
        g = train.groupby(TASK)[F]; m, s_ = g.mean(), g.std()
        Z = np.empty_like(X)
        for i, t in enumerate(df[TASK].values):
            mu = m.loc[t].values if t in m.index else gmu
            sd = s_.loc[t].values if t in s_.index else gsd
            mu = np.where(np.isfinite(mu), mu, gmu)
            sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, gsd)   # fallback to global SD
            Z[i] = (X[i] - mu) / sd
    Z = np.where(np.isfinite(Z), Z, 0.0)       # NaN / inf in raw features -> 0 (= train mean)
    return np.clip(Z, -10, 10)

def icc_cols(R, S):               # vectorised ICC(2,1) per column, mean over columns
    n = R.shape[0]; X = np.stack([R, S], 2)            # n,p,2
    m = X.mean((0, 2)); r = X.mean(2); c = X.mean(0)
    msr = 2*((r-m)**2).sum(0)/(n-1); msc = n*((c-m[:, None])**2).sum(1)/1
    res = X - r[:, :, None] - c[None] + m[None, :, None]
    mse = (res**2).sum((0, 2))/(n-1)
    icc = (msr-mse)/(msr+mse+2*(msc-mse)/n)
    return np.nanmean(icc)

def sp(x, y): return spearmanr(x, y)[0]
def auc(y, s): return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan

res, point_rows, dump_rows, contrib_rows = {}, [], [], []
for f in a.fams.split(","):
    F = [c for c in fcols(train, f) if train[c].std() > 1e-8 and real[c].std() > 1e-8]
    nn = sum(df[c].isna().sum() for df in [train, real] + swaps for c in fcols(train, f))
    if nn: print(f"[{f}] warning: {nn} NaN values in raw features (set to train mean)")
    if not F: continue
    Ztr = zscore(train, F); Zr = zscore(real, F)
    trd = pd.DataFrame(Ztr, columns=F); trd[SUB] = train[SUB].values; trd["label"] = train["label"].values
    sm = trd.groupby(SUB).agg({**{c: "mean" for c in F}, "label": "first"})
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=a.C, max_iter=5000)).fit(sm[F].values, sm["label"].values)
    Zs = [zscore(s, F) for s in swaps]
    sr = clf.decision_function(Zr); sss = [clf.decision_function(z) for z in Zs]
    if a.contrib:   # score is linear: score_bias = sum_j w_eff_j * mean(Zswap_j - Zreal_j)
        w_eff = clf[-1].coef_[0] / clf[0].scale_
        dlt = np.mean([(Z - Zr).mean(0) for Z in Zs], 0)
        for j, c in enumerate(F):
            contrib_rows.append({"fam": f, "feature": c, "w_eff": w_eff[j], "mean_delta_sd": dlt[j], "contrib": w_eff[j]*dlt[j]})
    subj = real[SUB].values; lab = real["label"].values; us = np.unique(subj)
    subj_lab = {u: lab[subj == u][0] for u in us}
    idx_by = {u: np.where(subj == u)[0] for u in us}

    def metrics(sample):               # sample: array of subject ids (with repeats)
        ii = np.concatenate([idx_by[u] for u in sample])
        o = {k: [] for k in ["feat_icc", "feat_bias_sd", "score_spearman", "score_bias", "subj_spearman", "subj_auc_real", "subj_auc_swap"]}
        sy = np.array([subj_lab[u] for u in sample])
        mr = np.array([sr[idx_by[u]].mean() for u in sample])
        for Z, ss in zip(Zs, sss):
            o["feat_icc"].append(icc_cols(Zr[ii], Z[ii]))
            o["feat_bias_sd"].append(np.mean(Z[ii] - Zr[ii]))      # already in train-SD units
            o["score_spearman"].append(sp(sr[ii], ss[ii])); o["score_bias"].append(np.mean(ss[ii]-sr[ii]))
            ms = np.array([ss[idx_by[u]].mean() for u in sample])
            o["subj_spearman"].append(sp(mr, ms)); o["subj_auc_real"].append(auc(sy, mr)); o["subj_auc_swap"].append(auc(sy, ms))
        return {k: np.mean(v) for k, v in o.items()}

    pt = metrics(us)
    if a.dump:
        for u in us:
            ii = idx_by[u]
            dump_rows.append({"fam": f, "subject": u, "label": subj_lab[u], "n_vid": len(ii),
                "real": sr[ii].mean(), "swap": np.mean([ss[ii].mean() for ss in sss]),
                "score_bias": np.mean([np.mean(ss[ii]-sr[ii]) for ss in sss]),
                "feat_bias": np.mean([np.mean(Z[ii]-Zr[ii]) for Z in Zs])})
    bs = pd.DataFrame([metrics(rg.choice(us, len(us))) for _ in range(a.B)])
    lo, hi = bs.quantile(.025), bs.quantile(.975)
    # floors
    fl = {"fl_split_spearman": [], "fl_split_SB": [], "fl_split_auc": [], "fl_x_icc": [], "fl_x_score_spearman": []}
    tk = real[TASK].values
    for _ in range(50):
        A, Bh, ok = {}, {}, []
        for u in us:
            ix = rg.permutation(idx_by[u])
            if len(ix) >= 2: A[u] = sr[ix[:len(ix)//2]].mean(); Bh[u] = sr[ix[len(ix)//2:]].mean(); ok.append(u)
        xa = np.array([A[u] for u in ok]); xb = np.array([Bh[u] for u in ok]); r = sp(xa, xb)
        fl["fl_split_spearman"].append(r); fl["fl_split_SB"].append(2*r/(1+r))
        fl["fl_split_auc"].append(np.nanmean([auc([subj_lab[u] for u in ok], xa), auc([subj_lab[u] for u in ok], xb)]))
        pi, pj = [], []
        for i in range(len(real)):
            c = [j for j in idx_by[subj[i]] if tk[j] != tk[i]]
            if c: pi.append(i); pj.append(rg.choice(c))
        fl["fl_x_icc"].append(icc_cols(Zr[pi], Zr[pj])); fl["fl_x_score_spearman"].append(sp(sr[pi], sr[pj]))
    fl = {k: np.mean(v) for k, v in fl.items()}
    row = {"fam": f, "n_feat": len(F)}
    for k, v in pt.items(): row[k] = f"{v:.3f} [{lo[k]:.2f},{hi[k]:.2f}]"
    row.update({k: round(v, 3) for k, v in fl.items()}); point_rows.append(row)

if a.contrib:
    C = pd.DataFrame(contrib_rows); C.to_csv(a.contrib, index=False)
    for f, g in C.groupby("fam"):
        tot = g["contrib"].sum(); g = g.reindex(g["contrib"].abs().sort_values(ascending=False).index)
        print(f"\n[{f}] total score_bias (sum of contrib) = {tot:.3f}; top 8 features")
        print(g.head(8).round(3).to_string(index=False))
if a.dump: pd.DataFrame(dump_rows).to_csv(a.dump, index=False)
R = pd.DataFrame(point_rows).set_index("fam"); R.to_csv(a.out)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print("\nSWAP vs REAL (mean over seeds, 95% cluster-bootstrap CI over subjects)")
print(R[["n_feat", "feat_icc", "feat_bias_sd", "score_spearman", "score_bias"]].to_string())
print("\nSUBJECT LEVEL")
print(R[["subj_spearman", "subj_auc_real", "subj_auc_swap"]].to_string())
print("\nFLOORS (real only)")
print(R[["fl_split_spearman", "fl_split_SB", "fl_split_auc", "fl_x_icc", "fl_x_score_spearman"]].to_string())
