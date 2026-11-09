"""Leave-one-fold-out XGBoost on 100-frame clip features, using folds.csv.
For each fold k: train on real clips of the other folds, test on clips of fold k.
Outputs: train/test metrics (clip level + subject level), feature importances (gain, SHAP), AU weights.

python XGBoost_folds.py --clips clip_features.csv --folds folds.csv --fams lvl,std,amp --out_dir output/xgb_folds
"""
import argparse, os, json
import numpy as np, pandas as pd
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

ap = argparse.ArgumentParser()
ap.add_argument("--clips", nargs="+", required=True, help="csv of clip features (cols: name, subject_id, label, AU_<fam>_<i>)")
ap.add_argument("--folds", default="folds.csv")
ap.add_argument("--fams", default="lvl,std,amp")
ap.add_argument("--exclude", nargs="*", default=["HC-S26", "PD-S32"])
ap.add_argument("--out_dir", default="output/xgb_folds")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--beta", type=float, default=0.5, help="SHAP share vs gain in AU score")
ap.add_argument("--w_min", type=float, default=3)
ap.add_argument("--w_max", type=float, default=12)
ap.add_argument("--numAU", type=int, default=25)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
SUB = "subject_id"

df = pd.concat([pd.read_csv(p) for p in a.clips], ignore_index=True)
assert not df["name"].duplicated().any(), "duplicate names across files"
if SUB not in df:
    df[SUB] = df["name"].str.extract(r"((?:PD|HC)-S\d+)")[0]
df = df[~df[SUB].isin(a.exclude)]
fo = pd.read_csv(a.folds)
fo["fold"] = fo["fold"] + 1  # folds.csv is 0-based; report folds as 1..5
df["fold"] = df[SUB].map(dict(zip(fo[SUB], fo["fold"])))
assert df["fold"].notna().all(), sorted(df[df["fold"].isna()][SUB].unique())
fams = a.fams.split(",")
F = [c for c in df.columns if c.startswith("AU_") and c.split("_")[1] in fams]
print(f"{len(F)} features, {len(df)} clips, {df[SUB].nunique()} subjects")


def make_model(seed):
    return XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=3,
                         min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                         random_state=seed, n_jobs=-1)


def metrics(y, p):
    yh = (p >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, yh), prec=precision_score(y, yh, zero_division=0),
                rec=recall_score(y, yh, zero_division=0), f1=f1_score(y, yh, zero_division=0),
                auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan)


def subj_mean(d, p):
    t = d[[SUB, "label"]].copy(); t["p"] = p
    return t.groupby(SUB).agg(label=("label", "first"), p=("p", "mean")).reset_index()


rows, imp_rows, subj_rows = [], [], []
for k in sorted(df["fold"].unique()):
    tr, te = df[df["fold"] != k], df[df["fold"] == k]
    assert not set(tr[SUB]) & set(te[SUB])
    Xtr, ytr, Xte, yte = tr[F].values, tr["label"].values, te[F].values, te["label"].values
    ptr, pte, gain, shp = [], [], [], []
    for s in range(a.seeds):
        m = make_model(s).fit(Xtr, ytr)
        ptr.append(m.predict_proba(Xtr)[:, 1]); pte.append(m.predict_proba(Xte)[:, 1])
        b = m.get_booster()
        g = b.get_score(importance_type="gain")
        gain.append([g.get(f"f{i}", 0.0) for i in range(len(F))])
        sv = b.predict(xgb.DMatrix(Xtr), pred_contribs=True)[:, :-1]   # train-only SHAP
        shp.append(np.abs(sv).mean(0))
    ptr, pte = np.mean(ptr, 0), np.mean(pte, 0)
    gain, shp = np.mean(gain, 0), np.mean(shp, 0)
    for split, d, p in (("train", tr, ptr), ("test", te, pte)):
        sd = subj_mean(d, p)
        rows.append(dict(fold=k, split=split, level="clip", n=len(d), **metrics(d["label"].values, p)))
        rows.append(dict(fold=k, split=split, level="subject", n=len(sd), **metrics(sd["label"].values, sd["p"].values)))
        if split == "test":
            subj_rows.append(sd.assign(fold=k))
    for f, g_, s_ in zip(F, gain, shp):
        imp_rows.append(dict(fold=k, feature=f, gain=g_, shap=s_))
    print(f"fold {k}: " + " | ".join(f"{r['split']}/{r['level']} auc={r['auc']:.3f} acc={r['acc']:.3f}"
                                      for r in rows[-4:]))

R = pd.DataFrame(rows); R.to_csv(f"{a.out_dir}/metrics_per_fold.csv", index=False)
M = R.groupby(["split", "level"])[["acc", "prec", "rec", "f1", "auc"]].agg(["mean", "std"]).round(3)
M.to_csv(f"{a.out_dir}/metrics_mean.csv")
print("\n=== mean over folds ===\n", M.to_string())
pd.concat(subj_rows).to_csv(f"{a.out_dir}/test_subject_scores.csv", index=False)

# importance -> normalise per fold, average, stability-shrink, map to AU weights
I = pd.DataFrame(imp_rows)
mm = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-8)
for c in ("gain", "shap"):
    I[c + "_n"] = I.groupby("fold")[c].transform(mm)
I["score"] = a.beta * I["shap_n"] + (1 - a.beta) * I["gain_n"]
S = I.groupby("feature").agg(gain=("gain", "mean"), shap=("shap", "mean"),
                             score=("score", "mean"), score_sd=("score", "std")).reset_index()
S["stable"] = S["score"] / (1 + S["score_sd"] / (S["score"] + 1e-8))
S = S.sort_values("score", ascending=False)
S.to_csv(f"{a.out_dir}/feature_importance.csv", index=False)
print("\n=== top 15 features ===\n", S.head(15).round(4).to_string(index=False))

# per-AU weight (max over selected families), min-max scaled to [w_min, w_max]
S["au"] = S["feature"].str.extract(r"_(\d+)$")[0].astype(int)
au = S.groupby("au")["stable"].max().reindex(range(a.numAU)).fillna(0).values
w = np.round(a.w_min + (a.w_max - a.w_min) * mm(au)).astype(int)
np.save(f"{a.out_dir}/au_weights.npy", w)
open(f"{a.out_dir}/au_weights.txt", "w").write(" ".join(map(str, w)) + "\n")
print("\nAU weights:", w)

# per-fold AU weights: built ONLY from the model trained on the other folds
# (no information from the held-out fold), so they can be used to fine-tune the fold-k model.
I["au"] = I["feature"].str.extract(r"_(\d+)$")[0].astype(int)
WF = {}
for k, g in I.groupby("fold"):
    auk = g.groupby("au")["score"].max().reindex(range(a.numAU)).fillna(0).values
    wk = np.round(a.w_min + (a.w_max - a.w_min) * mm(auk)).astype(int)
    WF[int(k)] = wk
    np.save(f"{a.out_dir}/au_weights_fold{k}.npy", wk)
    open(f"{a.out_dir}/au_weights_fold{k}.txt", "w").write(" ".join(map(str, wk)) + "\n")
    print(f"AU weights fold {k}:", wk)
pd.DataFrame(WF).T.rename_axis("fold").to_csv(f"{a.out_dir}/au_weights_per_fold.csv")
