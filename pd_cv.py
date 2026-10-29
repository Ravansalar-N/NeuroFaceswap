"""
Is there a generalizable PD signal in the AU features?  (all 76 subjects pooled)

* one row per VIDEO, subject-grouped CV (no subject appears in both train and test)
* subject score = mean of that subject's out-of-fold video scores
* task one-hot as covariate (handles different tasks / missing tasks)
* ablation over feature families + confound baselines ('task_only', 'meta')
* subject-level bootstrap CI and (optional) permutation test

Usage (real-video feature CSVs of train and test, built with pd_features.py):
    python pd_cv.py --csv out/real_train_features.csv out/real_test_features.csv \
        --model logreg --n_repeats 20 --n_perm 200 \
        --family_sets "var7;lvl;std;amp;vel;act;glob;var7,amp,vel;all;task_only;meta"
Optional: --meta meta.csv (columns: subject_id,gender) to stratify folds and report within-gender AUC.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FAMILIES = ['var7', 'lvl', 'std', 'amp', 'vel', 'act']


def make_model(kind, seed):
    if kind == 'logreg':
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             LogisticRegression(C=0.1, max_iter=5000))
    from xgboost import XGBClassifier            # handles NaN natively (missing tasks / features)
    return XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=5,
                         subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=-1)


def load(csvs, tasks=None):
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    df = df.drop_duplicates('name').reset_index(drop=True)
    if tasks:
        df = df[df.task.isin(tasks)].reset_index(drop=True)
    return df


def build_X(df, set_name, task_cov):
    dummies = pd.get_dummies(df.task).astype(float)
    if set_name == 'task_only':
        return dummies
    if set_name == 'meta':
        return pd.concat([df[['n_frames', 'active_frac']], dummies], axis=1)
    fams = FAMILIES + ['glob'] if set_name == 'all' else set_name.split(',')
    cols = []
    for f in fams:
        cols += [c for c in df.columns if c.startswith('GL_' if f == 'glob' else f'AU_{f}_')]
    if not cols:
        raise ValueError(f'no columns for set "{set_name}"')
    X = df[cols]
    return pd.concat([X, dummies], axis=1) if task_cov else X


def oof_subject_scores(X, groups, y_video, strat_video, kind, seed, n_splits):
    """One repeat of subject-grouped, stratified CV -> Series(subject -> mean OOF video score)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    Xv = X.values
    score = np.full(len(Xv), np.nan)
    for tr, te in sgkf.split(Xv, strat_video, groups=groups):
        m = make_model(kind, seed)
        m.fit(Xv[tr], y_video[tr])
        score[te] = m.predict_proba(Xv[te])[:, 1]
    return pd.Series(score).groupby(groups).mean()


def cv_auc(X, df, subj_label, strata, kind, n_repeats, n_splits, seed0=0):
    groups = df.subject_id.values
    y_video = df.subject_id.map(subj_label).values
    strat_video = df.subject_id.map(strata).values
    aucs, scores = [], []
    for r in range(n_repeats):
        s = oof_subject_scores(X, groups, y_video, strat_video, kind, seed0 + r, n_splits)
        aucs.append(roc_auc_score(subj_label.loc[s.index], s))
        scores.append(s)
    mean_score = pd.concat(scores, axis=1).mean(axis=1)
    return np.array(aucs), mean_score


def boot_ci(subj_label, score, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = subj_label.loc[score.index].values
    s = score.values
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        out.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(out, [2.5, 97.5])


def make_strata(subj_label, gender):
    if gender is None:
        return subj_label.astype(int).to_dict()
    g = gender.reindex(subj_label.index).fillna('unk')
    codes = {v: i for i, v in enumerate(sorted(g.unique()))}
    return {s: int(subj_label[s]) * len(codes) + codes[g[s]] for s in subj_label.index}


def perm_test(X, df, subj_label, gender, kind, observed, n_perm, n_splits, seed=123):
    """Permute subject labels; compare the observed mean AUC with single-repeat null AUCs (slightly conservative)."""
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = pd.Series(rng.permutation(subj_label.values), index=subj_label.index)
        a, _ = cv_auc(X, df, perm, make_strata(perm, gender), kind, 1, n_splits, seed0=int(rng.integers(1e6)))
        null.append(a[0])
    null = np.array(null)
    return (1 + np.sum(null >= observed)) / (1 + n_perm), null


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', nargs='+', required=True)
    ap.add_argument('--meta', default=None)
    ap.add_argument('--tasks', default=None, help='comma list, e.g. E01,E02')
    ap.add_argument('--model', default='logreg', choices=['logreg', 'xgb'])
    ap.add_argument('--n_splits', type=int, default=5)
    ap.add_argument('--n_repeats', type=int, default=20)
    ap.add_argument('--n_perm', type=int, default=0)
    ap.add_argument('--no_task_cov', action='store_true')
    ap.add_argument('--family_sets', default='var7;lvl;std;amp;vel;act;glob;all;task_only;meta')
    ap.add_argument('--out_csv', default='cv_scores.csv')
    ap.add_argument('--out_csv_sbj', default='cv_scores_sbj.csv')
    a = ap.parse_args()

    df = load(a.csv, a.tasks.split(',') if a.tasks else None)
    subj_label = df.groupby('subject_id').label.first()
    gender = None
    if a.meta:
        gender = pd.read_csv(a.meta).set_index('subject_id').gender
    strata = make_strata(subj_label, gender)

    print(f'{len(df)} videos | {len(subj_label)} subjects '
          f'(PD={int(subj_label.sum())}, HC={int((1 - subj_label).sum())})')
    print('subjects per task x label (check coverage / balance):')
    print(df.groupby(['task', 'label']).subject_id.nunique().unstack(fill_value=0).rename(columns={0: 'HC', 1: 'PD'}))
    print()

    table, all_scores = [], {}
    for set_name in a.family_sets.split(';'):
        X = build_X(df, set_name, not a.no_task_cov)
        aucs, score = cv_auc(X, df, subj_label, strata, a.model, a.n_repeats, a.n_splits)
        lo, hi = boot_ci(subj_label, score)
        row = {'features': set_name, 'auc_mean': aucs.mean(), 'auc_sd_over_repeats': aucs.std(),
               'auc_of_avg_score': roc_auc_score(subj_label.loc[score.index], score),
               'boot_ci_lo': lo, 'boot_ci_hi': hi}
        if a.n_perm > 0:
            row['perm_p'], _ = perm_test(X, df, subj_label, gender, a.model, aucs.mean(), a.n_perm, a.n_splits)
        if gender is not None:
            g = gender.reindex(score.index)
            for gv in g.dropna().unique():
                idx = g[g == gv].index
                y = subj_label.loc[idx]
                if y.nunique() == 2:
                    row[f'auc_{gv}'] = roc_auc_score(y, score.loc[idx])
        table.append(row)
        all_scores[set_name] = score
        print(pd.DataFrame([row]).round(3).to_string(index=False, header=len(table) == 1))
    pd.DataFrame(table).to_csv(a.out_csv, index=False)
    pd.DataFrame(all_scores).to_csv(a.out_csv_sbj, index_label='subject_id')
    print(f'\nResults table saved to: {a.out_csv}')
    print(f'Per-subject out-of-fold scores saved to: {a.out_csv_sbj}')
    print('Read this as: features AUC clearly above task_only/meta AND CI above 0.5 -> real signal;\n'
          'features AUC ~ task_only/meta -> the classifier mostly learns task mix / neutral time / video length.')


if __name__ == '__main__':
    main()
