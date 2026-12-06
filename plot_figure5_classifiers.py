#!/usr/bin/env python3
"""Plot out-of-fold SVM/XGBoost results with paired subject bootstrap CIs.

XGBoost uses probability >= 0.5; SVM uses its saved default class predictions.
Swap-trained margin or probability differences are intentionally not reported:
the separately trained classifiers do not share a common score scale.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FEATURES = ("level", "amplitude", "velocity", "combined")
MODELS = ("real", "base", "f1_wall")
SEEDS = ("original", "s1", "s2", "s3", "s4")
LABELS = {"real": "Real", "base": "Base", "f1_wall": "NeuroFaceSwap"}
COLORS = {"real": "#777777", "base": "#1f77b4", "f1_wall": "#ff7f0e"}
DISPLAY = ("Level", "Amplitude", "Velocity", "Combined")
FORMATS = ("png", "pdf", "svg")
DPI = 300


def import_predictions(root, classifier, regime, feature):
    if classifier == "xgboost" and regime == "real_trained":
        df = pd.read_csv(root / "simple_au_xgboost" / f"scores_{feature}_per_subject_and_seed.csv")
        df = df.rename(columns={f"score_{feature}": "score"})
        df = df[df.model.isin(MODELS)].copy()
        df["prediction"] = (df.score >= .5).astype(int)
    elif classifier == "xgboost":
        df = pd.read_csv(root / "swap_trained_xgboost/subject_predictions.csv")
        df = df[(df.feature_set == feature) & df.model.isin(MODELS)].copy()
        df["prediction"] = (df.score >= .5).astype(int)
        real = df[df.model == "real"]
        cols = ["fold", "subject", "label"]
        if real.groupby(cols).score.nunique().max() != 1:
            raise ValueError("Real reference predictions differ across seeds")
        df = pd.concat([df[df.model != "real"],
                        real[real.seed == "original"].assign(seed="real")], ignore_index=True)
    else:
        real = pd.read_csv(root / "svm_real/subject_predictions.csv")
        real = real[real.feature_set == feature].copy()
        real["model"], real["seed"] = "real", "real"
        df = pd.read_csv(root / "svm_swap/subject_predictions.csv")
        df = df[(df.feature_set == feature) & df.test_model.isin(("base", "f1_wall"))].copy()
        if regime == "real_trained":
            df = df[df.train_model == "real"]
        else:
            df = df[df.train_model == df.test_model]
        df = df.rename(columns={"test_model": "model"})
        df = pd.concat([real, df], ignore_index=True)
        df = df.rename(columns={"decision_score": "score"})
    if df.groupby("subject").fold.nunique().max() != 1 or df.groupby("subject").label.nunique().max() != 1:
        raise ValueError("Inconsistent participant folds or labels")
    return df


def data_arrays(frame):
    identity = ["fold", "subject", "label"]
    if frame.duplicated(identity + ["model", "seed"]).any():
        raise ValueError("Duplicate subject/model/seed prediction")
    columns = [("real", "real")] + [(model, seed) for model in MODELS[1:] for seed in SEEDS]
    scores = frame.pivot(index=identity, columns=["model", "seed"], values="score")
    predictions = frame.pivot(index=identity, columns=["model", "seed"], values="prediction")
    if any(key not in scores.columns or key not in predictions.columns for key in columns):
        raise ValueError("Missing model or seed")
    scores, predictions = scores[columns], predictions[columns]
    if scores.isna().any().any() or predictions.isna().any().any():
        raise ValueError("Missing paired predictions")
    return scores, predictions


def batch_auc(pos, neg):
    dif = pos[..., :, None, :] - neg[..., None, :, :]
    return np.mean((dif > 0) + .5 * (dif == 0), axis=(-3, -2, -1))


def calculate(scores, predictions, feature, classifier, regime, n_boot, rng):
    folds = sorted(scores.index.get_level_values("fold").unique())
    metrics = ("auc", "balanced_accuracy") + (("score_mae",) if regime == "real_trained" else ())
    estimates = {(metric, model): [] for metric in metrics for model in MODELS
                 if not (metric == "score_mae" and model == "real")}
    reps = {key: np.zeros(n_boot) for key in estimates}
    for fold in folds:
        sc = scores.xs(fold, level="fold")
        pr = predictions.xs(fold, level="fold")
        if not sc.index.equals(pr.index):
            raise ValueError("Predictions and scores are not aligned")
        labels = sc.index.get_level_values("label").to_numpy()
        pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        if not len(pos) or not len(neg) or len(pos) + len(neg) != len(labels):
            raise ValueError("Both classes are required in every fold")
        pi = rng.choice(pos, (n_boot, len(pos)))
        ni = rng.choice(neg, (n_boot, len(neg)))
        indices = np.concatenate([ni, pi], axis=1)
        real = sc[("real", "real")].to_numpy()[:, None]
        for model in MODELS:
            if model == "real":
                value = real
                pred = pr[("real", "real")].to_numpy()[:, None]
            else:
                value = sc[model].loc[:, list(SEEDS)].to_numpy()
                pred = pr[model].loc[:, list(SEEDS)].to_numpy()
            auc = batch_auc(value[pos], value[neg])
            boot_auc = batch_auc(value[pi], value[ni])
            bac = ((pred[pos] == 1).mean() + (pred[neg] == 0).mean()) / 2
            boot_bac = ((pred[pi] == 1).mean(axis=(1, 2)) +
                        (pred[ni] == 0).mean(axis=(1, 2))) / 2
            for metric, point, boot in (("auc", auc, boot_auc), ("balanced_accuracy", bac, boot_bac)):
                estimates[(metric, model)].append(point)
                reps[(metric, model)] += boot / len(folds)
            if regime == "real_trained" and model != "real":
                error = np.abs(value - real).mean(axis=1)
                estimates[("score_mae", model)].append(error.mean())
                reps[("score_mae", model)] += error[indices].mean(axis=1) / len(folds)
    result = []
    for (metric, model), values in estimates.items():
        lo, hi = np.percentile(reps[(metric, model)], (2.5, 97.5))
        result.append(dict(classifier=classifier, regime=regime, metric=metric, feature=feature,
                           model=model, estimate=np.mean(values), ci_low=lo, ci_high=hi,
                           n_subjects=len(scores), n_folds=len(folds),
                           n_seeds=1 if model == "real" else len(SEEDS)))
    return result


def plot(table, classifier, regime, metric, out):
    fig, ax = plt.subplots(figsize=(9.5, 5))
    selected = table[(table.classifier == classifier) & (table.regime == regime) & (table.metric == metric)]
    models = MODELS if metric != "score_mae" else MODELS[1:]
    for offset, model in zip(np.linspace(-.22, .22, len(models)), models):
        rows = selected[selected.model == model].set_index("feature").loc[list(FEATURES)]
        vals = rows.estimate.to_numpy()
        error = np.vstack((vals - rows.ci_low.to_numpy(), rows.ci_high.to_numpy() - vals))
        ax.errorbar(np.arange(len(FEATURES)) + offset, vals, yerr=error, fmt="o",
                    color=COLORS[model], capsize=4, markersize=6, label=LABELS[model])
    ax.set_xticks(np.arange(len(FEATURES)), DISPLAY)
    ax.set_xlabel("Feature set")
    if metric in ("auc", "balanced_accuracy"):
        ax.set_ylim(0, 1.05)
        ax.axhline(.5, color="gray", ls="--", lw=1)
        ax.set_ylabel("ROC AUC" if metric == "auc" else "Balanced accuracy")
    else:
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Mean absolute score change from Real" if classifier == "xgboost"
                      else "Mean absolute decision-margin change from Real")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, ncol=len(models))
    fig.tight_layout()
    for fmt in FORMATS:
        fig.savefig(out / f"{classifier}_{regime}_{metric}.{fmt}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/paper_figures/figure5/classifiers"))
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.iterations < 100:
        parser.error("Use at least 100 bootstrap samples")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    output = []
    for classifier in ("xgboost", "svm"):
        for regime in ("real_trained", "swap_trained"):
            for feature in FEATURES:
                predictions = import_predictions(args.results, classifier, regime, feature)
                scores, labels = data_arrays(predictions)
                output.extend(calculate(scores, labels, feature, classifier, regime, args.iterations, rng))
    table = pd.DataFrame(output)
    table.to_csv(args.out / "classifier_plot_estimates.csv", index=False)
    for classifier in ("xgboost", "svm"):
        for regime in ("real_trained", "swap_trained"):
            for metric in ("auc", "balanced_accuracy") + (("score_mae",) if regime == "real_trained" else ()):
                plot(table, classifier, regime, metric, args.out)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
