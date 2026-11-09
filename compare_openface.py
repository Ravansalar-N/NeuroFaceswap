"""Paired OpenFace analysis of two models against real clips.

Example: python compare_openface.py --models base f1_wall --num-folds 5
Inputs are video_samples/foldN/CLIP.csv and output/test_samples/MODEL_foldN/CLIP.csv.
Frame quality filtering is shared by both models. AU intensity is OpenFace's
0-5 scale; intensity >=1 is counted as active. Active windows are selected
from real motion only. Bootstrap and permutation resample paired subjects.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from compare_models_stat import add_fdr, mean_stats, subject_means

CLIP = re.compile(r'^((?:PD|HC)-S\d+)-(E\d+)$')
AU_COLUMN = re.compile(r'^AU(\d+)_r$')


def read_clip(path, confidence):
    frame = pd.read_csv(path, skipinitialspace=True)
    frame.columns = frame.columns.str.strip()
    for column in ('frame', 'success', 'confidence'):
        if column not in frame:
            raise ValueError(f'{path}: missing {column}')
    if frame.frame.duplicated().any():
        raise ValueError(f'{path}: duplicate frame numbers')
    frame = frame.set_index('frame').sort_index()
    frame['quality'] = (frame.success == 1) & (frame.confidence >= confidence)
    return frame


def extract_metrics(real, swaps, columns, win, stride, quantile, min_frames):
    names = [real.index.intersection(swap.index) for swap in swaps]
    common = names[0].intersection(names[1]).sort_values()
    frames = [table.loc[common] for table in (real, *swaps)]
    values = np.stack([table[columns].to_numpy(dtype=float) for table in frames])
    quality = np.logical_and.reduce([table.quality.to_numpy() for table in frames])
    quality &= np.isfinite(values).all(axis=(0, 2))
    if quality.sum() < min_frames:
        return None
    positions = common.to_numpy()
    adjacent = quality[1:] & quality[:-1] & (np.diff(positions) == 1)
    lag = quality[7:] & quality[:-7] & (positions[7:] - positions[:-7] == 7)
    for offset in range(1, 7):
        lag &= quality[offset:offset - 7] & (positions[offset:offset - 7] == positions[:-7] + offset)
    if not adjacent.any() or not lag.any():
        return None
    metrics = {
        'lvl': values[:, quality, :].mean(axis=1),
        'std': values[:, quality, :].std(axis=1),
        'act': (values[:, quality, :] >= 1).mean(axis=1),
        'vel': np.abs(np.diff(values, axis=1)[:, adjacent, :]).mean(axis=1),
        'var7': (values[:, 7:, :] - values[:, :-7, :])[:, lag, :].var(axis=1),
    }
    windows = []
    for start in range(0, len(common) - win + 1, stride):
        end = start + win
        if quality[start:end].all() and np.all(np.diff(positions[start:end]) == 1):
            windows.append(values[:, start:end, :])
    if windows:
        motion = np.array([np.abs(np.diff(window[0], axis=0)).mean() for window in windows])
        selected = [window for window, value in zip(windows, motion) if value >= np.quantile(motion, quantile)]
        stack = np.stack(windows)
        active = np.stack(selected)
        metrics['amp'] = np.percentile(np.percentile(stack, 95, axis=2) - np.percentile(stack, 5, axis=2), 90, axis=0)
        metrics['alvl'] = active.mean(axis=(0, 2))
        metrics['astd'] = active.std(axis=2).mean(axis=0)
        metrics['aamp'] = np.percentile(np.percentile(active, 95, axis=2) - np.percentile(active, 5, axis=2), 90, axis=0)
        metrics['aact'] = (active >= 1).mean(axis=(0, 2))
        metrics['avel'] = np.abs(np.diff(active, axis=2)).mean(axis=(0, 2))
        metrics['avar7'] = (active[:, :, 7:, :] - active[:, :, :-7, :]).var(axis=2).mean(axis=0)
    return metrics, len(common), int(quality.sum()), len(windows)


def collect(root, folds, models, confidence, win, stride, quantile, min_frames):
    records, coverage = [], []
    for fold in folds:
        directories = [root / f'video_samples/fold{fold}'] + [root / f'output/test_samples/{model}_fold{fold}' for model in models]
        files = [{p.stem: p for p in directory.glob('*.csv') if CLIP.fullmatch(p.stem)} for directory in directories]
        common = sorted(set(files[0]) & set(files[1]) & set(files[2]))
        counts = {'fold': fold, 'real': len(files[0]), models[0]: len(files[1]), models[1]: len(files[2]),
                  'paired_clips': len(common), 'used_clips': 0, 'skipped_quality': 0,
                  'paired_frames': 0, 'valid_frames': 0, 'valid_windows': 0}
        if not common:
            raise ValueError(f'fold {fold}: no matching OpenFace clips')
        for clip in common:
            tables = [read_clip(group[clip], confidence) for group in files]
            columns = sorted(column for column in tables[0].columns if AU_COLUMN.fullmatch(column)
                             and all(column in table for table in tables[1:]))
            if not columns:
                raise ValueError(f'{clip}: no common OpenFace intensity columns')
            extracted = extract_metrics(tables[0], tables[1:], columns, win, stride, quantile, min_frames)
            if extracted is None:
                counts['skipped_quality'] += 1
                continue
            metrics, total, valid, windows = extracted
            counts['used_clips'] += 1
            counts['paired_frames'] += total
            counts['valid_frames'] += valid
            counts['valid_windows'] += windows
            subject, task = CLIP.fullmatch(clip).groups()
            for family, matrix in metrics.items():
                for index, column in enumerate(columns):
                    vals = matrix[:, index]
                    records.append(dict(fold=fold, subject=subject, label=int(subject.startswith('PD')),
                                        video=clip, task=task, family=family,
                                        au='AU' + AU_COLUMN.fullmatch(column).group(1),
                                        real=vals[0], **{models[0]: vals[1], models[1]: vals[2]}))
        coverage.append(counts)
    return pd.DataFrame(records), coverage


def make_tables(clips, folds, models, iterations, seed):
    rng = np.random.default_rng(seed)
    train_sd = []
    for fold in folds:
        train = clips[clips.fold != fold]
        scale = train.groupby(['family', 'au']).real.std(ddof=1).rename('train_sd').reset_index()
        scale['fold'] = fold
        train_sd.append(scale)
    clips = clips.merge(pd.concat(train_sd), on=['fold', 'family', 'au'], validate='many_to_one')
    clips['valid_scale'] = np.isfinite(clips.train_sd) & (clips.train_sd > 1e-8)
    for model in models:
        clips[f'error_{model}'] = (clips[model] - clips.real).abs() / clips.train_sd.where(clips.valid_scale)
    rows = []
    for (family, au), group in clips.groupby(['family', 'au']):
        for cohort, subset in [('all', group), ('PD', group[group.label == 1])]:
            if subset.empty:
                continue
            for model in models:
                paired = subset[['fold', 'subject', 'label', 'real', model]].rename(columns={'real': models[0], model: models[1]})
                estimate = mean_stats(subject_means(paired, models), iterations, rng, models)
                estimate['real_value'] = estimate.pop(models[0])
                estimate['swap_value'] = estimate.pop(models[1])
                rows.append(dict(domain='signed_real_vs_swap', family=family, au=au, cohort=cohort,
                                 comparison=f'{model} - real', **estimate))
            subset = subset[subset.valid_scale]
            if not subset.empty:
                paired = subset[['fold', 'subject', 'label', f'error_{models[0]}', f'error_{models[1]}']].rename(
                    columns={f'error_{models[0]}': models[0], f'error_{models[1]}': models[1]})
                estimate = mean_stats(subject_means(paired, models), iterations, rng, models)
                rows.append(dict(domain='standardized_absolute_error', family=family, au=au, cohort=cohort,
                                 comparison=f'{models[1]} - {models[0]}', **estimate))
    results = pd.DataFrame(rows)
    results['p_fdr_bh'] = np.nan
    for _, index in results.groupby(['domain', 'cohort']).groups.items():
        results.loc[index, 'p_fdr_bh'] = add_fdr(results.loc[index].copy()).p_fdr_bh
    aggregate = []
    for (family, cohort), group in clips[clips.valid_scale].groupby(['family', clips.label.map({0: 'HC', 1: 'PD'})]):
        if cohort != 'PD':
            continue
        paired = group[['fold', 'subject', 'label', f'error_{models[0]}', f'error_{models[1]}']].rename(
            columns={f'error_{models[0]}': models[0], f'error_{models[1]}': models[1]})
        aggregate.append(dict(domain='family_standardized_error_PD', family=family,
                              **mean_stats(subject_means(paired, models), iterations, rng, models)))
    summary = add_fdr(pd.DataFrame(aggregate)) if aggregate else pd.DataFrame()
    return clips, results, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--models', nargs=2, required=True)
    parser.add_argument('--num-folds', type=int, default=5)
    parser.add_argument('--out-dir', type=Path, default=Path('results/openface_comparison'))
    parser.add_argument('--iterations', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--confidence', type=float, default=0.8)
    parser.add_argument('--win', type=int, default=50)
    parser.add_argument('--stride', type=int, default=25)
    parser.add_argument('--active-quantile', type=float, default=0.75)
    parser.add_argument('--min-frames', type=int, default=60)
    args = parser.parse_args()
    if args.num_folds < 2 or args.iterations < 100 or args.win < 8 or args.stride < 1 or args.min_frames < 8:
        parser.error('at least two folds, 100 iterations, window >= 8 and positive stride are required')
    if not 0 <= args.confidence <= 1 or not 0 <= args.active_quantile <= 1:
        parser.error('confidence and active-quantile must be between 0 and 1')
    reserved = {'fold','subject','label','video','task','family','au','real','train_sd','valid_scale',
                'domain','cohort','comparison','difference','ci_low','ci_high','p_value','p_fdr_bh',
                'n_subjects','n_folds'}
    if len(set(args.models)) != 2 or any(not m or m in reserved or '/' in m or chr(92) in m for m in args.models):
        parser.error('model names must be distinct path-free names and not reserved columns')
    folds = list(range(1, args.num_folds + 1))
    clips, coverage = collect(args.root, folds, args.models, args.confidence, args.win, args.stride, args.active_quantile, args.min_frames)
    if clips.empty:
        raise ValueError('no paired valid OpenFace clips')
    clips, results, summary = make_tables(clips, folds, args.models, args.iterations, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    clips.to_csv(args.out_dir / 'clip_features.csv', index=False)
    fold_subjects = clips[clips.valid_scale & (clips.label == 1)].groupby(
        ['fold', 'family', 'subject'], as_index=False)[
        [f'error_{model}' for model in args.models]].mean()
    fold_summary = fold_subjects.groupby(['fold', 'family']).agg(
        n_subjects=('subject', 'nunique'),
        **{model: (f'error_{model}', 'mean') for model in args.models}).reset_index()
    fold_summary['difference'] = fold_summary[args.models[1]] - fold_summary[args.models[0]]
    fold_summary.to_csv(args.out_dir / 'fold_summary_PD.csv', index=False)
    results.to_csv(args.out_dir / 'per_au_comparisons.csv', index=False)
    summary.to_csv(args.out_dir / 'family_summary_PD.csv', index=False)
    meta = dict(models=args.models, folds=folds, iterations=args.iterations, seed=args.seed,
                confidence=args.confidence, min_frames=args.min_frames, window=args.win,
                stride=args.stride, active_quantile=args.active_quantile, coverage=coverage,
                details='AU intensity scale 0-5; act fraction >=1; paired success/confidence filtering; '
                'velocity/lag require consecutive valid frames; windows require all valid consecutive frames; '
                'active windows selected by real intensity motion; train SD from other selected folds; '
                'subject paired bootstrap and randomization; BH corrected within domain and cohort; '
                'these estimates condition on trained models and do not establish clinical symptom preservation.')
    (args.out_dir / 'coverage_and_methods.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'Saved to {args.out_dir}')


if __name__ == '__main__':
    main()
