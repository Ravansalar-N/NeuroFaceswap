"""Paired comparison of AU-derived features, PD classifier scores and ArcFace.

Run: python compare_models_stat.py --models base f1_wall --dump-models base f1 --num-folds 5
Bootstrap resamples subjects within each fold and diagnosis. Permutation swaps
model labels within subjects. All estimates average folds with equal weight.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FAMILIES = ('lvl', 'std', 'amp', 'vel', 'act', 'var7', 'alvl', 'astd',
            'aamp', 'avel', 'aact', 'avar7')
AU_NAMES = (1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 32)


def read_features(path):
    data = pd.read_csv(path)
    if data.name.duplicated().any():
        raise ValueError(f'duplicate video names: {path}')
    return data.set_index('name')


def get_features(root, folds, models):
    data, au_data, coverage = [], [], []
    real = {fold: read_features(root / f'video_samples/fold{fold}/fold_features_act.csv')
            for fold in folds}
    for fold in folds:
        original = real[fold]
        model0, model1 = [read_features(root / f'output/test_samples/{model}_fold{fold}/swap_features_act.csv')
                    for model in models]
        names = original.index.intersection(model0.index).intersection(model1.index)
        coverage.append(dict(fold=fold, real=len(original), paired=len(names), **{models[0]: len(model0), models[1]: len(model1)}))
        if names.empty:
            raise ValueError(f'fold {fold}: no paired videos')
        original, model0, model1 = (frame.loc[names] for frame in (original, model0, model1))
        for frame in (model0, model1):
            for column in ('subject_id', 'label', 'task'):
                if not original[column].equals(frame[column]):
                    raise ValueError(f'fold {fold}: inconsistent {column}')
        train = pd.concat([real[other] for other in folds if other != fold])
        for family in FAMILIES:
            columns = [col for col in train if col.startswith(f'AU_{family}_')
                       and col in original and col in model0 and col in model1]
            sd = train[columns].std(ddof=1)
            columns = sd.index[np.isfinite(sd) & (sd > 1e-8)].tolist()
            if not columns:
                continue
            arrays = [frame[columns].to_numpy(dtype=float) for frame in (original, model0, model1)]
            valid = np.logical_and.reduce([np.isfinite(array) for array in arrays])
            for idx, name in enumerate(names):
                mask = valid[idx]
                if not mask.any():
                    continue
                scale = sd[columns].to_numpy()[mask]
                error = [np.mean(np.abs(array[idx, mask] - arrays[0][idx, mask]) / scale)
                         for array in arrays[1:]]
                subject = original.iloc[idx].subject_id
                label = int(original.iloc[idx].label)
                data.append(dict(fold=fold, subject=subject, label=label, family=family,
                                 video=name, **{models[0]: error[0], models[1]: error[1]}))
                for col_idx in np.flatnonzero(mask):
                    suffix = columns[col_idx].rsplit('_', 1)[-1]
                    if not suffix.isdigit():
                        continue
                    au_data.append(dict(fold=fold, subject=subject, label=label,
                                        family=family, video=name, au_index=int(suffix),
                                        **{models[0]: abs(arrays[1][idx, col_idx] - arrays[0][idx, col_idx]) / sd[columns[col_idx]],
                                           models[1]: abs(arrays[2][idx, col_idx] - arrays[0][idx, col_idx]) / sd[columns[col_idx]]}))
    return pd.DataFrame(data), pd.DataFrame(au_data), coverage


def get_identity(root, folds, models, identity_threshold=None):
    data, coverage = [], []
    for fold in folds:
        directories = [root / f'video_samples/fold{fold}',
                       root / f'output/test_samples/{models[0]}_fold{fold}',
                       root / f'output/test_samples/{models[1]}_fold{fold}']
        files = [{path.name: path for path in directory.glob('*_id.npy')} for directory in directories]
        common = sorted(set(files[0]) & set(files[1]) & set(files[2]))
        counts = dict(fold=fold, real=len(files[0]), paired=len(common), used=0,
                      invalid_or_unaligned=0, valid_frames=0, template_eligible=0,
                      **{models[0]: len(files[1]), models[1]: len(files[2])})
        real_means = {}
        for real_name, path in files[0].items():
            embeddings = np.load(path)
            if embeddings.ndim != 2:
                continue
            norms = np.linalg.norm(embeddings, axis=1)
            valid_real = np.isfinite(embeddings).all(axis=1) & (norms > 1e-8)
            if valid_real.any():
                real_means[real_name] = (embeddings[valid_real] / norms[valid_real, None]).mean(axis=0)
        for name in common:
            stem = name[:-7]
            manifests = [directory / f'{stem}_frames.npy' for directory in directories[1:]]
            if not all(path.exists() for path in manifests):
                counts['invalid_or_unaligned'] += 1
                continue
            indices = [np.load(path) for path in manifests]
            real, model0, model1 = [np.load(group[name]) for group in files]
            if (real.ndim != 2 or model0.shape != real.shape or model1.shape != real.shape or
                    not np.array_equal(indices[0], indices[1]) or
                    not np.array_equal(indices[0], np.arange(len(real)))):
                counts['invalid_or_unaligned'] += 1
                continue
            valid = np.logical_and.reduce([np.isfinite(array).all(axis=1) &
                                           (np.linalg.norm(array, axis=1) > 1e-8)
                                           for array in (real, model0, model1)])
            if not valid.any():
                counts['invalid_or_unaligned'] += 1
                continue
            real = real[valid]
            distances, rejection_rates = [], []
            for swap in (model0[valid], model1[valid]):
                cosine = np.sum(real * swap, axis=1) / (np.linalg.norm(real, axis=1) * np.linalg.norm(swap, axis=1))
                distances.append(np.mean(1 - cosine))
                rejection_rates.append(np.mean(cosine < identity_threshold)
                                       if identity_threshold is not None else np.nan)
            subject = stem.rsplit('-', 1)[0]
            if not subject.startswith(('PD-', 'HC-')):
                raise ValueError(f'unknown subject: {name}')
            other_means = [value for other, value in real_means.items()
                           if other != name and other[:-7].rsplit('-', 1)[0] == subject]
            template_distances = [np.nan, np.nan, np.nan]
            if other_means:
                template = np.mean(other_means, axis=0)
                template_norm = np.linalg.norm(template)
                if np.isfinite(template_norm) and template_norm > 1e-8:
                    template = template / template_norm
                    for index, array in enumerate((real, model0[valid], model1[valid])):
                        norms = np.linalg.norm(array, axis=1)
                        template_distances[index] = np.mean(1 - (array @ template) / norms)
                    counts['template_eligible'] += 1
            data.append(dict(fold=fold, subject=subject, label=int(subject.startswith('PD-')),
                             video=stem, template_real=template_distances[0],
                             valid_frames=int(valid.sum()), total_frames=len(valid),
                             **{models[0]: distances[0], models[1]: distances[1],
                                f'template_{models[0]}': template_distances[1],
                                f'template_{models[1]}': template_distances[2],
                                f'rejection_{models[0]}': rejection_rates[0],
                                f'rejection_{models[1]}': rejection_rates[1]}))
            counts['used'] += 1
            counts['valid_frames'] += int(valid.sum())
        coverage.append(counts)
    return pd.DataFrame(data), coverage


def get_scores(root, folds, dump_models, models):
    rows = []
    for fold in folds:
        model0, model1 = [pd.read_csv(root / f'results/dump_{model}_fold{fold}.csv')
                    for model in dump_models]
        merged = model0.merge(model1, on=['fam', 'subject'], how='outer', validate='one_to_one',
                            suffixes=('_first', '_second'), indicator=True)
        if ((merged['_merge'] != 'both').any() or
                not (merged.label_first == merged.label_second).all() or
                not np.allclose(merged.real_first, merged.real_second)):
            raise ValueError(f'fold {fold}: dump subjects, labels or real scores disagree')
        merged = merged.rename(columns={'label_first': 'label',
                                        'swap_first': models[0], 'swap_second': models[1]})
        merged['fold'] = fold
        rows.append(merged)
    return pd.concat(rows, ignore_index=True)


def subject_means(frame, models):
    return frame.groupby(['fold', 'subject', 'label'], as_index=False)[[models[0], models[1]]].mean()


def mean_stats(frame, iterations, rng, models):
    points, boot, permutation = [], [], []
    for _, fold in frame.groupby('fold', sort=True):
        strata = [group[[models[0], models[1]]].to_numpy() for _, group in fold.groupby('label')]
        values = np.vstack(strata)
        points.append(values.mean(axis=0))
        sample = np.concatenate([group[rng.integers(len(group), size=(iterations, len(group)))]
                                 for group in strata], axis=1)
        boot.append(sample.mean(axis=1))
        diff = values[:, 1] - values[:, 0]
        permutation.append((rng.choice([-1, 1], size=(iterations, len(diff))) * diff).mean(axis=1))
    return summarize(frame, points, boot, permutation, iterations, models)



def identity_assessment(identity, models, iterations, rng, threshold, margin):
    rows = []
    for cohort, subset in [('all', identity), ('PD', identity[identity.label == 1])]:
        subjects = subject_means(subset, models)
        groups = []
        for _, fold in subjects.groupby('fold', sort=True):
            strata = [group[[models[0], models[1]]].to_numpy() for _, group in fold.groupby('label')]
            groups.append(strata)
        point, samples = [], []
        for strata in groups:
            point.append(np.vstack(strata).mean(axis=0))
            draw = np.concatenate([group[rng.integers(len(group), size=(iterations, len(group)))]
                                   for group in strata], axis=1)
            samples.append(draw.mean(axis=1))
        estimate = np.mean(point, axis=0)
        bootstrap = np.mean(samples, axis=0)
        differences = bootstrap[:, 1] - bootstrap[:, 0]
        for index, model in enumerate(models):
            lo, hi = np.quantile(bootstrap[:, index], [0.025, 0.975])
            rows.append(dict(cohort=cohort, metric='matched_frame_distance', model=model,
                             n_subjects=len(subjects), estimate=estimate[index],
                             ci_low=lo, ci_high=hi, threshold=np.nan, margin=np.nan,
                             ni_lower_bound=np.nan, noninferior=None))
        if threshold is not None:
            rate_data = subset[['fold', 'subject', 'label', f'rejection_{models[0]}', f'rejection_{models[1]}']].rename(
                columns={f'rejection_{models[0]}': f'{models[0]}', f'rejection_{models[1]}': f'{models[1]}'})
            rates = subject_means(rate_data, models)
            for index, model in enumerate(models):
                folds = []
                for _, fold in rates.groupby('fold', sort=True):
                    strata = [group[[f'{models[0]}', f'{models[1]}']].to_numpy() for _, group in fold.groupby('label')]
                    sample = np.concatenate([group[rng.integers(len(group), size=(iterations, len(group)))]
                                             for group in strata], axis=1)
                    folds.append((np.vstack(strata).mean(axis=0), sample.mean(axis=1)))
                values = np.mean([fold[0] for fold in folds], axis=0)
                draws = np.mean([fold[1] for fold in folds], axis=0)
                lo, hi = np.quantile(draws[:, index], [0.025, 0.975])
                rows.append(dict(cohort=cohort, metric='fraction_frames_below_similarity_threshold',
                                 model=model, n_subjects=len(rates), estimate=values[index],
                                 ci_low=lo, ci_high=hi, threshold=threshold, margin=np.nan,
                                 ni_lower_bound=np.nan, noninferior=None))
        if margin is not None:
            lower = np.quantile(differences, 0.05)
            lo, hi = np.quantile(differences, [0.025, 0.975])
            rows.append(dict(cohort=cohort, metric='distance_difference_noninferiority',
                             model=f'{models[1]} - {models[0]}', n_subjects=len(subjects),
                             estimate=estimate[1] - estimate[0], ci_low=lo, ci_high=hi,
                             threshold=np.nan, margin=margin, ni_lower_bound=lower,
                             noninferior=bool(lower > -margin)))
    return pd.DataFrame(rows)


def auc(positive, negative):
    comparison = positive[:, :, None] - negative[:, None, :]
    return ((comparison > 0) + 0.5 * (comparison == 0)).mean(axis=(1, 2))


def auc_stats(frame, iterations, rng, models):
    points, boot, permutation = [], [], []
    for _, fold in frame.groupby('fold', sort=True):
        pos = fold.loc[fold.label == 1, models].to_numpy()
        neg = fold.loc[fold.label == 0, models].to_numpy()
        if not len(pos) or not len(neg):
            raise ValueError('each fold must have PD and HC subjects for AUC')
        def calc(positive, negative):
            return np.stack([auc(positive[:, :, idx], negative[:, :, idx]) for idx in (0, 1)], axis=1)
        points.append(calc(pos[None], neg[None])[0])
        pp = pos[rng.integers(len(pos), size=(iterations, len(pos)))]
        nn = neg[rng.integers(len(neg), size=(iterations, len(neg)))]
        boot.append(calc(pp, nn))
        pp = np.broadcast_to(pos, (iterations, *pos.shape)).copy()
        nn = np.broadcast_to(neg, (iterations, *neg.shape)).copy()
        for array in (pp, nn):
            switch = rng.integers(2, size=array.shape[:2]).astype(bool)
            array[switch] = array[switch][:, ::-1]
        trial = calc(pp, nn)
        permutation.append(trial[:, 1] - trial[:, 0])
    return summarize(frame, points, boot, permutation, iterations, models)


def summarize(frame, points, boot, permutation, iterations, models):
    point = np.mean(points, axis=0)
    samples = np.mean(boot, axis=0)
    difference = point[1] - point[0]
    low, high = np.quantile(samples[:, 1] - samples[:, 0], [0.025, 0.975])
    null = np.mean(permutation, axis=0)
    p_value = (1 + np.sum(np.abs(null) >= abs(difference))) / (iterations + 1)
    return dict(n_subjects=len(frame), n_folds=len(points),
                difference=difference, ci_low=low, ci_high=high, p_value=p_value,
                **{models[0]: point[0], models[1]: point[1]})


def add_fdr(results, group_columns=('domain',)):
    results['p_fdr_bh'] = np.nan
    for _, index in results.groupby(list(group_columns)).groups.items():
        p_values = results.loc[index, 'p_value'].to_numpy()
        order = np.argsort(p_values)
        adjusted = p_values[order] * len(order) / np.arange(1, len(order) + 1)
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        reordered = np.empty_like(adjusted)
        reordered[order] = np.minimum(adjusted, 1)
        results.loc[index, 'p_fdr_bh'] = reordered
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out-dir', type=Path, default=Path('results/model_comparison'))
    fold_args = parser.add_mutually_exclusive_group()
    fold_args.add_argument('--num-folds', type=int, help='number of folds, numbered from 1')
    fold_args.add_argument('--folds', type=int, nargs='+', help='explicit fold numbers')
    parser.add_argument('--models', nargs=2, metavar=('MODEL_1', 'MODEL_2'),
                        help='directory prefixes in output/test_samples, without _foldN (default: base f1_v3_wall)')
    parser.add_argument('--dump-models', nargs=2, metavar=('DUMP_1', 'DUMP_2'),
                        help='model names in results/dump_<name>_foldN.csv (defaults to --models)')
    parser.add_argument('--output', default='paired_statistics.csv',
                        help='summary CSV filename within --out-dir')
    parser.add_argument('--identity-threshold', type=float,
                        help='externally calibrated cosine similarity threshold for matched frames')
    parser.add_argument('--identity-ni-margin', type=float,
                        help='pre-specified maximum acceptable decrease in mean ID distance (0 to 2)')
    parser.add_argument('--iterations', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.num_folds is not None:
        if args.num_folds < 2:
            parser.error('--num-folds must be at least 2')
        args.folds = list(range(1, args.num_folds + 1))
    elif args.folds is None:
        args.folds = [1, 2, 3, 4, 5]
    if args.iterations < 100 or len(args.folds) < 2 or len(set(args.folds)) != len(args.folds) or min(args.folds) < 1:
        parser.error('at least 100 iterations and two distinct positive folds are required')
    if args.identity_threshold is not None and (not np.isfinite(args.identity_threshold) or
                                                not -1 <= args.identity_threshold <= 1):
        parser.error('--identity-threshold must be a finite cosine similarity between -1 and 1')
    if args.identity_ni_margin is not None and (not np.isfinite(args.identity_ni_margin) or
                                                not 0 < args.identity_ni_margin <= 2):
        parser.error('--identity-ni-margin must be finite and in (0, 2]')
    default_models = args.models is None
    if default_models:
        args.models = ['base', 'f1_v3_wall']
    if len(set(args.models)) != 2:
        parser.error('--models must name two different models')
    if args.dump_models is None:
        args.dump_models = ['base', 'f1v3wall'] if default_models else args.models
    reserved = {'domain', 'family', 'cohort', 'n_subjects', 'n_folds', 'difference',
                'ci_low', 'ci_high', 'p_value', 'p_fdr_bh', 'fold', 'subject',
                'label', 'video', 'valid_frames', 'total_frames', 'template_real',
                f'template_{args.models[0]}', f'template_{args.models[1]}', f'rejection_{args.models[0]}', f'rejection_{args.models[1]}',
                'au_index', 'au_name', 'n_videos', 'n_families', 'real', 'paired', 'used',
                'invalid_or_unaligned', 'template_eligible', 'valid_frames', 'model', 'metric', 'estimate'}
    if any(name in reserved for name in args.models):
        parser.error('model names must not conflict with output column names')
    if len(set(args.dump_models)) != 2:
        parser.error('--dump-models must name two different dump prefixes')
    for name in args.models + args.dump_models:
        if not name or name in ('.', '..') or '/' in name or chr(92) in name:
            parser.error('model names must be directory or filename prefixes, not paths')
    if Path(args.output).name != args.output or chr(92) in args.output or not args.output.lower().endswith('.csv'):
        parser.error('--output must be a CSV filename without directories')
    if args.output in ('identity_paired_videos.csv', 'identity_subjects.csv', 'identity_assessment.csv', 'identity_reference.csv', 'per_au_PD_exploratory.csv', 'per_au_family_exploratory.csv', 'per_au_family_PD_exploratory.csv', 'per_au_family_HC_exploratory.csv', 'per_au_family_all_exploratory.csv'):
        parser.error('--output conflicts with a supporting output filename')
    rng = np.random.default_rng(args.seed)
    features, per_au, feature_coverage = get_features(args.root, args.folds, args.models)
    identity, identity_coverage = get_identity(args.root, args.folds, args.models, args.identity_threshold)
    scores = get_scores(args.root, args.folds, args.dump_models, args.models)
    if features.empty or per_au.empty or identity.empty:
        raise ValueError('no paired features, AU features or identity observations')
    rows = []
    for family, clips in features.groupby('family'):
        for cohort, subset in [('all', clips), ('PD', clips[clips.label == 1])]:
            rows.append(dict(domain='feature_mae_train_sd', family=family, cohort=cohort,
                             **mean_stats(subject_means(subset, args.models), args.iterations, rng, args.models)))
    for cohort, subset in [('all', identity), ('PD', identity[identity.label == 1])]:
        rows.append(dict(domain='identity_cosine_distance', family='all', cohort=cohort,
                         **mean_stats(subject_means(subset, args.models), args.iterations, rng, args.models)))
    for family, group in scores.groupby('fam'):
        rows.append(dict(domain='classifier_auc', family=family, cohort='all',
                         **auc_stats(group, args.iterations, rng, args.models)))
    reference_rows = []
    for cohort, subset in [('all', identity), ('PD', identity[identity.label == 1])]:
        subset = subset.dropna(subset=['template_real', f'template_{args.models[0]}', f'template_{args.models[1]}'])
        if not subset.empty:
            for model, column in zip(args.models, (f'template_{args.models[0]}', f'template_{args.models[1]}')):
                paired = subset[['fold', 'subject', 'label', 'template_real', column]].rename(
                    columns={'template_real': args.models[0], column: args.models[1]})
                reference_rows.append(dict(domain='identity_vs_other_real_template', family=model,
                                           cohort=cohort, **mean_stats(subject_means(paired, args.models), args.iterations, rng, args.models)))
    results = add_fdr(pd.DataFrame(rows))
    au_rng = np.random.default_rng(args.seed + 1)
    au_rows = []
    for (family, au_index), group in per_au.groupby(['family', 'au_index']):
        au_name = f'AU{AU_NAMES[au_index]}' if 0 <= au_index < len(AU_NAMES) else ''
        for cohort, subset in [('all', group),
                               ('PD', group[group.label == 1]),
                               ('HC', group[group.label == 0])]:
            if subset.empty:
                continue
            au_rows.append(dict(
                domain='per_au_family', family=family, cohort=cohort,
                au_index=au_index, au_name=au_name,
                n_videos=len(subset[['fold', 'video']].drop_duplicates()),
                n_families=1,
                **mean_stats(subject_means(subset, args.models),
                             args.iterations, au_rng, args.models)))
    # Adjust across available AUs separately within each family and cohort.
    au_results = add_fdr(pd.DataFrame(au_rows),
                         group_columns=('domain', 'family', 'cohort'))
    au_results = au_results.sort_values(['cohort', 'family', 'au_index'])
    reference_results = add_fdr(pd.DataFrame(reference_rows)) if reference_rows else pd.DataFrame()
    assessment = identity_assessment(identity, args.models, args.iterations, rng,
                                     args.identity_threshold, args.identity_ni_margin)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out_dir / args.output, index=False)
    au_results.to_csv(args.out_dir / 'per_au_family_exploratory.csv', index=False)
    for cohort in ('PD', 'HC', 'all'):
        au_results.loc[au_results.cohort == cohort].to_csv(
            args.out_dir / f'per_au_family_{cohort}_exploratory.csv', index=False)
    identity.to_csv(args.out_dir / 'identity_paired_videos.csv', index=False)
    subject_means(identity, args.models).to_csv(args.out_dir / 'identity_subjects.csv', index=False)
    assessment.to_csv(args.out_dir / 'identity_assessment.csv', index=False)
    reference_results.rename(columns={'family': 'model', args.models[0]: 'real_distance',
                                      args.models[1]: 'swap_distance'}).to_csv(
        args.out_dir / 'identity_reference.csv', index=False)
    metadata = dict(folds=args.folds, models=args.models, dump_models=args.dump_models,
                    summary_filename=args.output, iterations=args.iterations, seed=args.seed,
                    feature_coverage=feature_coverage, identity_coverage=identity_coverage,
                    identity_threshold=args.identity_threshold, identity_ni_margin=args.identity_ni_margin,
                    per_au_method='PD subjects; normalized absolute feature error averaged over available '
                    'family-video entries within subjects; equal fold weighting; paired subject bootstrap '
                    'and randomization; BH correction across AU channels',
                    interpretation=f'difference = {args.models[1]} - {args.models[0]}; lower feature MAE is better; larger identity '
                    'distance indicates lower source similarity, not established anonymity; AUC higher is '
                    'better but does not establish preservation of symptoms',
                    limitations='CI conditions on these folds and trained models; training-seed variation '
                    'is not estimated. Identity vectors come from generator crops, not final composited '
                    'frames; target identity, external recognizer and verification calibration are not evaluated. '
                    'User-provided thresholds and margins are not calibrated or justified by this script.')
    (args.out_dir / 'coverage_and_methods.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(results.to_string(index=False, float_format=lambda value: f'{value:.4f}'))
    if not reference_results.empty:
        print('\nReal-versus-swap distances to the other-video real template:')
        print(reference_results.rename(columns={'family': 'model', args.models[0]: 'real_distance',
                                                args.models[1]: 'swap_distance'}).to_string(index=False,
                                                float_format=lambda value: f'{value:.4f}'))
    print('\nIdentity assessment:')
    print(assessment.to_string(index=False, float_format=lambda value: f'{value:.4f}'))
    print(f'\nSaved results to {args.out_dir}')


if __name__ == '__main__':
    main()
