#!/usr/bin/env python3
"""Two-row identity/feature tradeoff plots.

Example:
  python plot_identity_tradeoff_editable.py --root . --identity id_imgs/m5.png
Input: results/five_seed_both_models/{identity_videos_by_seed,au_subject_metrics_by_seed}.csv
and the real/swapped *_id.npy files in the project's standard fold directories.
Change STYLE or the command-line options for another dataset or appearance.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import t
import torch
import torch.nn.functional as F

STYLE = {
    "figsize": (14, 8.3),
    "dpi": 300,
    "colors": {"Base": "#D67C00", "F1Wall": "#0072B2"},
    "reference_real": "#666666",
    "reference_target": "#793EA1",
    "marker_size": 4.5,
    "cap_size": 3,
    "grid_alpha": .2,
    "xlim": (0, 1.12),
    "ylim": (-.03, .70),
    "families": ("lvl", "amp", "vel"),
    "formats": ("png", "pdf", "svg"),
}
SEEDS = ("original", "s1", "s2", "s3", "s4")


def target_embedding(root, image_path, checkpoint, detector_root):
    from insightface_func.face_detect_crop_single import Face_detect_crop
    detector = Face_detect_crop(name="buffalo_l", root=str(detector_root))
    detector.prepare(ctx_id=-1, det_thresh=.6, det_size=(256, 256), mode="None")
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read identity image: {image_path}")
    found = detector.get(image, 224)
    if found is None:
        raise ValueError("Identity image has no detected face")
    rgb = cv2.cvtColor(found[0][0], cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float()[None] / 255
    tensor = F.interpolate(tensor, size=(112, 112))
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    network = torch.load(checkpoint, map_location="cpu", weights_only=False).eval()
    with torch.no_grad():
        return F.normalize(network((tensor - mean) / std), dim=1)[0].numpy()


def normalized(array):
    if array.ndim != 2:
        raise ValueError("Identity embeddings must have shape (frames, dimensions)")
    norm = np.linalg.norm(array, axis=1)
    valid = np.isfinite(array).all(axis=1) & np.isfinite(norm) & (norm > 1e-8)
    output = np.full(array.shape, np.nan, dtype=float)
    output[valid] = array[valid] / norm[valid, None]
    return output


def calculate_identity(root, identity, target):
    records = []
    for fold, fold_data in identity.groupby("fold"):
        directory = root / "video_samples" / f"fold{fold}"
        real = {}
        for path in directory.glob("*_id.npy"):
            frames = normalized(np.load(path))
            if np.isfinite(frames).all(axis=1).any():
                real[path.name[:-7]] = frames
        video_rows = fold_data[["subject", "label", "video"]].drop_duplicates()
        for item in video_rows.itertuples(index=False):
            if item.video not in real:
                continue
            other = [np.nanmean(frames, axis=0) for name, frames in real.items()
                     if name != item.video and name.rsplit("-", 1)[0] == item.subject]
            if not other:
                continue
            template = np.mean(other, axis=0)
            norm = np.linalg.norm(template)
            if not np.isfinite(norm) or norm <= 1e-8:
                continue
            template = template / norm
            real_frames = real[item.video]
            files = []
            for model, prefix in (("Base", "base"), ("F1Wall", "f1_wall")):
                for seed in SEEDS:
                    suffix = "" if seed == "original" else "_" + seed
                    path = root / "output" / "test_samples" / f"{prefix}_fold{fold}{suffix}" / (item.video + "_id.npy")
                    if not path.exists():
                        raise FileNotFoundError(path)
                    frames = normalized(np.load(path))
                    if frames.shape != real_frames.shape:
                        raise ValueError(f"Unaligned frame dimensions: {path}")
                    manifest = path.with_name(item.video + "_frames.npy")
                    if not manifest.exists() or not np.array_equal(np.load(manifest), np.arange(len(frames))):
                        raise ValueError(f"Missing or unaligned frame manifest: {manifest}")
                    files.append((model, seed, frames))
            valid = np.isfinite(real_frames).all(axis=1)
            for _, _, frames in files:
                valid &= np.isfinite(frames).all(axis=1)
            if not valid.any():
                continue
            real_distance = np.mean(1 - real_frames[valid] @ template)
            target_distance = 1 - target @ template
            for model, seed, frames in files:
                records.append(dict(fold=fold, subject=item.subject, label=item.label,
                    video=item.video, model=model, seed=seed,
                    template_distance=np.mean(1 - frames[valid] @ template),
                    target_distance=np.mean(1 - frames[valid] @ target),
                    real_template=real_distance, template_target=target_distance))
        print(f"Processed fold {fold}", flush=True)
    return pd.DataFrame(records)


def equal_folds(frame, cols):
    return frame.groupby("fold")[cols].mean().mean()


def summarize(identity, features, iterations, seed):
    features = features[features.family.isin(STYLE["families"])].copy()
    features = features[features.seed != "base"]
    features["model"] = np.where(features.seed.str.startswith("base_"), "Base", "F1Wall")
    features["seed"] = features.seed.str.replace("base_", "", regex=False)
    features = features[features.seed.isin(SEEDS)]
    features = features.groupby(["fold", "subject", "label", "family", "model", "seed"],
                                as_index=False).abs_error.mean()
    values = ["template_distance", "target_distance", "real_template", "template_target"]
    identity = identity.groupby(["fold", "subject", "label", "model", "seed"],
                                as_index=False)[values].mean()
    frame = features.merge(identity, on=["fold", "subject", "label", "model", "seed"],
                           validate="many_to_one")
    rng = np.random.default_rng(seed)
    result = []
    for family in STYLE["families"]:
        for model in ("Base", "F1Wall"):
            group = frame[(frame.family == family) & (frame.model == model)]
            if group.empty or set(group.seed.unique()) != set(SEEDS):
                raise ValueError(f"Incomplete data for {family}, {model}")
            columns = values + ["abs_error"]
            subject = group.groupby(["fold", "subject", "label"], as_index=False)[columns].mean()
            estimates = equal_folds(subject, columns)
            seed_values = group.groupby(["seed", "fold"])[columns].mean().groupby("seed").mean()
            seed_halfwidth = seed_values.std(ddof=1) / np.sqrt(len(seed_values)) * t.ppf(.975, len(seed_values)-1)
            strata = [part for _, part in subject.groupby(["fold", "label"])]
            samples = np.empty((iterations, len(columns)))
            for iteration in range(iterations):
                sample = pd.concat([part.iloc[rng.integers(0, len(part), len(part))] for part in strata])
                samples[iteration] = equal_folds(sample, columns).to_numpy()
            lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
            record = dict(family=family, model=model, n_subjects=len(subject), n_seeds=len(seed_values))
            for index, column in enumerate(columns):
                record[column] = estimates[column]
                record[column+"_low"] = lo[index]
                record[column+"_high"] = hi[index]
                record[column+"_seed_halfwidth"] = seed_halfwidth[column]
            result.append(record)
    return pd.DataFrame(result)


def draw(summary, output, mode):
    fig, axes = plt.subplots(2, 3, figsize=STYLE["figsize"], sharex=True, sharey=True)
    for row, xcolumn in enumerate(("template_distance", "target_distance")):
        for col, family in enumerate(STYLE["families"]):
            axis = axes[row, col]
            data = summary[summary.family == family]
            reference = data.iloc[0]
            axis.axvline(reference.template_target, color=STYLE["reference_target"], ls=":", lw=1.8)
            if row == 0:
                axis.axvline(reference.real_template, color=STYLE["reference_real"], ls="--", lw=1.3)
                axis.scatter(reference.real_template, 0, marker="s", color=STYLE["reference_real"], s=25)
            for point in data.itertuples():
                x, y = getattr(point, xcolumn), point.abs_error
                if mode == "bootstrap":
                    xe = [[x - getattr(point, xcolumn+"_low")], [getattr(point, xcolumn+"_high") - x]]
                    ye = [[y - point.abs_error_low], [point.abs_error_high - y]]
                else:
                    xe, ye = getattr(point, xcolumn+"_seed_halfwidth"), point.abs_error_seed_halfwidth
                kw = dict(fmt="o", color=STYLE["colors"][point.model], capsize=STYLE["cap_size"],
                          markersize=STYLE["marker_size"], elinewidth=1.2)
                axis.errorbar(x, y, xerr=xe, yerr=ye, **kw)
            axis.set_xlim(*STYLE["xlim"]); axis.set_ylim(*STYLE["ylim"])
            axis.grid(alpha=STYLE["grid_alpha"])
            axis.set_title(family.upper() if row == 0 else "")
            axis.set_xlabel("Cosine distance to " + ("real template" if row == 0 else "target ID"))
            if col == 0:
                axis.set_ylabel("Normalized feature MAE from Real")
    first = summary.iloc[0]
    handles = [Line2D([0], [0], marker="o", lw=0, color=STYLE["colors"][model], label=model)
               for model in ("Base", "F1Wall")]
    handles.extend([Line2D([0],[0],color=STYLE["reference_real"],ls="--",
                    label=f"Real to template: {first.real_template:.3f}"),
                    Line2D([0],[0],color=STYLE["reference_target"],ls=":",
                    label=f"Target ID to template: {first.template_target:.3f}")])
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("95% " + ("subject bootstrap intervals" if mode == "bootstrap" else "intervals across five seeds"))
    fig.tight_layout(rect=(0,.055,1,.96))
    for ext in STYLE["formats"]:
        fig.savefig(output / f"identity_tradeoff_two_rows_{mode}.{ext}",
                    dpi=STYLE["dpi"], bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--identity", type=Path, default=Path("id_imgs/m5.png"))
    parser.add_argument("--input-dir", type=Path, default=Path("results/five_seed_both_models"))
    parser.add_argument("--output", type=Path, default=Path("results/paper_figures"))
    parser.add_argument("--checkpoint", type=Path, default=Path("arcface_model/arcface_checkpoint.tar"))
    parser.add_argument("--detector-root", type=Path, default=Path("insightface_func/models"))
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()
    if args.iterations < 100:
        parser.error("--iterations must be at least 100")
    root = args.root.resolve()
    os.chdir(root)
    output = root / args.output
    output.mkdir(parents=True, exist_ok=True)
    identity = pd.read_csv(root / args.input_dir / "identity_videos_by_seed.csv")
    features = pd.read_csv(root / args.input_dir / "au_subject_metrics_by_seed.csv")
    target = target_embedding(root, root / args.identity, root / args.checkpoint, root / args.detector_root)
    observations = calculate_identity(root, identity, target)
    if observations.empty:
        raise ValueError("No aligned identity observations")
    observations.to_csv(output / "identity_tradeoff_two_rows_video_data.csv", index=False)
    summary = summarize(observations, features, args.iterations, args.random_seed)
    summary.to_csv(output / "identity_tradeoff_two_rows_summary.csv", index=False)
    for mode in ("bootstrap", "seeds"):
        draw(summary, output, mode)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
