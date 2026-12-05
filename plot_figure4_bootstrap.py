#!/usr/bin/env python3
"""Figure 4: paired subject-bootstrap intervals for raw AU errors.

Run from the project root:
  python plot_figure4_bootstrap.py
The feature file must follow analyze_simple_au.py's video/model/seed schema.
Error is abs(mean AU group in swap - mean AU group in real) per video.
The same subject bootstrap samples are used for both methods.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STYLE = {
    "figsize": (13.5, 9),
    "dpi": 300,
    "colors": {"base": "#1f77b4", "f1_wall": "#ff7f0e"},
    "labels": {"base": "Base", "f1_wall": "ClinSwap"},
    "cohorts": ("HC", "PD", "All"),
    "families": ("lvl", "amplitude", "velocity"),
    "family_labels": {"lvl": "Level", "amplitude": "Amplitude", "velocity": "Velocity"},
    "groups": {
        "Upper": (1, 2, 4, 5, 6, 7),
        "Lower": (9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 32),
        "Selected": (1, 12, 15, 17, 25),
    },
    "formats": ("png", "pdf", "svg"),
}
SEEDS = ("original", "s1", "s2", "s3", "s4")
MODELS = ("base", "f1_wall")


def get_video_groups(features, source):
    identifiers = ["fold", "subject", "label", "video", "model", "seed"]
    groupdefs = STYLE["groups"] if source == "OpenGraphAU" else {"AU45": (45,)}
    selection = features[(features.source == source) & features.model.isin(("real", *MODELS))].copy()
    output = []
    for name, numbers in groupdefs.items():
        expected = {f"AU{number}" for number in numbers}
        part = selection[selection.au.isin(expected)].copy()
        counts = part.groupby(identifiers).au.nunique()
        if part.empty or not counts.eq(len(expected)).all():
            raise ValueError(f"Missing AU observations in {source}/{name}")
        if part.duplicated(identifiers + ["au"]).any():
            raise ValueError(f"Duplicate AU observations in {source}/{name}")
        grouped = part.groupby(identifiers, as_index=False)[list(STYLE["families"])].mean()
        grouped["category"] = name
        output.append(grouped)
    return pd.concat(output, ignore_index=True)


def paired_subjects(videos):
    keys = ["fold", "subject", "label", "video", "category"]
    features = list(STYLE["families"])
    real = videos[videos.model == "real"][keys + features].copy()
    if real.duplicated(keys).any():
        raise ValueError("Duplicate real video observations")
    paired = videos[videos.model.isin(MODELS)].merge(real, on=keys, suffixes=("", "_real"),
                                                      validate="many_to_one")
    for family in features:
        paired[family] = (paired[family] - paired[family + "_real"]).abs()
    paired = paired.groupby(["fold", "subject", "label", "category", "model", "seed"],
                            as_index=False)[features].mean()
    expected = pd.MultiIndex.from_product([MODELS, SEEDS])
    results = []
    for category, family in ((category, family)
                                    for category in videos.category.unique()
                                    for family in features):
        pivot = paired[paired.category == category].pivot(
            index=["fold", "subject", "label"], columns=["model", "seed"], values=family)
        if not expected.isin(pivot.columns).all():
            raise ValueError(f"Missing seed in {category}/{family}")
        pivot = pivot.reindex(columns=expected).dropna()
        if pivot.empty:
            raise ValueError(f"No complete paired subjects in {category}/{family}")
        subject = pd.DataFrame({model: pivot[model].mean(axis=1) for model in MODELS}).reset_index()
        subject["category"], subject["family"] = category, family
        results.append(subject)
    return pd.concat(results, ignore_index=True)


def bootstrap(subjects, iterations, random_seed):
    rng = np.random.default_rng(random_seed)
    output = []
    for (family, category), part in subjects.groupby(["family", "category"], sort=False):
        for cohort in STYLE["cohorts"]:
            selected = part if cohort == "All" else part[part.label == (0 if cohort == "HC" else 1)]
            folds = sorted(selected.fold.unique())
            if len(folds) < 2:
                raise ValueError(f"Insufficient folds in {cohort}/{family}/{category}")
            estimate = selected.groupby("fold")[list(MODELS)].mean().mean()
            sampled_folds = []
            for fold in folds:
                current = selected[selected.fold == fold]
                chunks = []
                for _, stratum in current.groupby("label"):
                    matrix = stratum[list(MODELS)].to_numpy(float)
                    indices = rng.integers(0, len(matrix), size=(iterations, len(matrix)))
                    chunks.append(matrix[indices].sum(axis=1))
                sampled_folds.append(sum(chunks) / len(current))
            replicates = np.mean(sampled_folds, axis=0)
            low, high = np.percentile(replicates, [2.5, 97.5], axis=0)
            for index, model in enumerate(MODELS):
                output.append(dict(source=("OpenFace" if category == "AU45" else "OpenGraphAU"),
                                   family=family, category=category, cohort=cohort, model=model,
                                   estimate=estimate[model], ci_low=low[index], ci_high=high[index],
                                   n_subjects=len(selected), n_folds=len(folds), n_seeds=len(SEEDS)))
    return pd.DataFrame(output)


def plot(summary, source, output):
    categories = list(STYLE["groups"]) if source == "OpenGraphAU" else ["AU45"]
    fig, axes = plt.subplots(3, 3, figsize=STYLE["figsize"], squeeze=False)
    for row, family in enumerate(STYLE["families"]):
        family_data = summary[(summary.source == source) & (summary.family == family)]
        ymax = max(family_data.ci_high) * 1.16
        for column, cohort in enumerate(STYLE["cohorts"]):
            ax = axes[row, column]
            current = family_data[family_data.cohort == cohort]
            positions = np.arange(len(categories))
            for offset, model in zip((-.18, .18), MODELS):
                rows = current[current.model == model].set_index("category").loc[categories]
                values = rows.estimate.to_numpy()
                errors = np.vstack([values - rows.ci_low.to_numpy(), rows.ci_high.to_numpy() - values])
                ax.bar(positions + offset, values, width=.36, color=STYLE["colors"][model])
                ax.errorbar(positions + offset, values, yerr=errors, fmt="none", ecolor="black",
                            capsize=3, lw=1)
            ax.set_xticks(positions, categories)
            ax.set_ylim(0, ymax)
            ax.grid(axis="y", linestyle="--", alpha=.35)
            if row == 0:
                ax.set_title(cohort)
            if column == 0:
                ax.set_ylabel(STYLE["family_labels"][family] + " absolute error")
    handles = [plt.Rectangle((0, 0), 1, 1, color=STYLE["colors"][model], label=STYLE["labels"][model])
               for model in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .96))
    basename = "figure4_opengraph_bootstrap" if source == "OpenGraphAU" else "figure4_au45_bootstrap"
    for extension in STYLE["formats"]:
        fig.savefig(output / f"{basename}.{extension}", dpi=STYLE["dpi"], bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/simple_au_xgboost/features_per_video_and_seed.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/paper_figures/figure4"))
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()
    if args.iterations < 100:
        parser.error("--iterations must be at least 100")
    args.output.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(args.input)
    for col in list(STYLE["families"]):
        features[col] = pd.to_numeric(features[col], errors="raise")
    outputs = []
    for source in ("OpenGraphAU", "OpenFace"):
        subjects = paired_subjects(get_video_groups(features, source))
        subject_path = args.output / (("opengraph" if source == "OpenGraphAU" else "au45") + "_subject_errors.csv")
        subjects.to_csv(subject_path, index=False)
        result = bootstrap(subjects, args.iterations, args.random_seed)
        plot(result, source, args.output)
        outputs.append(result)
    summary = pd.concat(outputs, ignore_index=True)
    summary.to_csv(args.output / "figure4_bootstrap_estimates.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
