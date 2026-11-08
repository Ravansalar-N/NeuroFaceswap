# Paired base–f1 comparison

Run from the project root with an environment containing NumPy and pandas:

```bash
python compare_models_stat.py --models base f1_wall --dump-models base f1 \
    --num-folds 5 --out-dir results/model_comparison --output base_vs_f1.csv
```

## Commands for the current models

Run these commands from the project root. They save each comparison in a
separate directory so that its summary, identity results, and coverage do not
overwrite the outputs of another comparison.

### Base vs f1

```bash
python compare_models_stat.py --models base f1_wall --dump-models base f1 \
    --num-folds 5 --out-dir results/model_comparison/base_vs_f1 \
    --output base_vs_f1.csv
```

### Base vs f1v3

```bash
python compare_models_stat.py --models base f1_v3_wall --dump-models base f1v3wall \
    --folds 1 2 3 --out-dir results/model_comparison/base_vs_f1v3 \
    --output base_vs_f1v3.csv
```

### f1 vs f1v3

```bash
python compare_models_stat.py --models f1_wall f1_v3_wall --dump-models f1 f1v3wall \
    --folds 1 2 3 --out-dir results/model_comparison/f1_vs_f1v3 \
    --output f1_vs_f1v3.csv
```

Currently `dump_f1v3wall_fold1.csv` through `dump_f1v3wall_fold3.csv` are
available; folds 4 and 5 cannot be used for the f1v3 comparisons until the
corresponding model feature files, ID arrays and dumps are available. To
compare all three models on the same subjects and folds, use `--folds 1 2 3`
for base vs f1 as well. Normalization uses only the other selected folds,
so these results can differ from the five-fold comparison.

The two `--models` values are directory prefixes under `output/test_samples`,
without the `_foldN` suffix. When the dump filename prefixes differ, supply
`--dump-models` in the same order; otherwise they default to `--models`.
For example, the command above reads `base_fold1` and `f1_wall_fold1` along
with `dump_base_fold1.csv` and `dump_f1_fold1.csv`. `--num-folds 5` selects
folds 1 through 5; alternatively, use `--folds 1 2 3` to select explicit folds.
`--output` sets the summary CSV filename within `--out-dir`. Supporting
identity and metadata files retain their standard names, so use a different
`--out-dir` for each run to keep them separate. The default models are
`base` and `f1_v3_wall`, with dump prefixes `base` and `f1v3wall`.

The script also reads `video_samples/foldN/fold_features_act.csv` and matching
`_id.npy` and `_frames.npy` arrays in each model directory. Dump files must
have been created by `compare_swap.py` for those same feature files, using
identical train folds and classifier settings; the script checks paired subject
labels and real scores but cannot establish their provenance. Specify `--root`,
`--iterations`, or `--seed` as needed. When selecting a subset of folds, the
feature normalization uses only the other selected folds, which may differ
from the original model training set.

The summary CSV reports estimates, model 2 minus model 1, percentile 95%
paired bootstrap intervals, two-sided paired randomization p-values, and
Benjamini–Hochberg adjusted p-values within each analysis domain. Intervals
are unadjusted for multiple comparisons. Subject-level resampling is
stratified by fold and diagnosis, and fold estimates have equal weight.
Videos are first averaged within subject. This reflects uncertainty from
subjects conditional on the fitted fold models; it does not estimate
uncertainty from retraining or repeated seeds. The permutation test relies
on exchangeability of the model labels within subjects under the null.

Feature MAE is the average absolute real–swap difference across finite AU
features, each divided by the real training folds' global standard deviation.
The same videos and finite feature entries are used for both models, and
constant training features are excluded. It is reported for all participants
and for PD participants. Smaller errors indicate better preservation of
these extracted features, not direct clinical evidence of preserved symptoms.

`per_au_PD_exploratory.csv` reports one paired comparison per AU output
channel for PD subjects. For each channel, the real-versus-swap absolute
errors are standardized using the selected other folds' real-data standard
deviation, then averaged over available video-family observations within each
subject. Subjects and folds are weighted as in the main comparison. The file
contains the AU output index, OpenGraphAU AU name, video and family counts,
model-specific errors, difference (model 2 minus model 1), paired bootstrap
95% confidence interval, randomization p-value, and BH-adjusted p-value across
AU channels. Results are exploratory and use the common finite features and
videos of the two models; lower error indicates closer AU feature preservation.
The random generator for this table is independent of the main results.

Classifier AUC is computed within each fold from the existing subject scores,
then averaged across folds. A larger AUC means better PD/HC discrimination;
it is not, alone, proof of preserving each patient's symptoms.

Identity distance is the mean `1 - cosine` between corresponding real and
swapped ArcFace frame embeddings, then averaged by video and subject. Missing
or invalid frames are excluded jointly for both models, and both saved frame
index files must agree and correspond to the real clip indices. A greater
value means less similarity to the original under this particular encoder;
it does not establish a successful identity swap or privacy. These embeddings
are computed on generated crops before final compositing. No target identity,
calibrated verification threshold, held-out recognition model, or actual
re-identification attack is evaluated.

`coverage_and_methods.json` records video/frame coverage and settings;
`identity_paired_videos.csv` and `identity_subjects.csv` allow inspection of
paired identity observations. Coverage must be reviewed before interpretation.

## Identity assessment

`identity_reference.csv` compares, for each model separately, the distance
of a real clip and its swap from a template made from the subject's *other*
real videos in the same fold. The current clip is excluded from its template;
other real videos are equally weighted after averaging normalized frame
embeddings. Subjects without another usable real video cannot contribute to
that comparison; see `template_eligible` in `coverage_and_methods.json`.
The columns `real_distance` and `swap_distance` are means of subject means,
and `difference` is swap minus real. Paired bootstrap intervals and paired
randomization tests resample subjects within fold and label. The FDR correction
covers the models and cohorts in this table. This is evidence of a difference
from a same-person reference, not proof of unrecognizability.

`identity_assessment.csv` reports each model's matched-frame distance from
real and its subject-bootstrap confidence interval. Two optional arguments
add analyses, and neither has a default scientific threshold:

- `--identity-threshold T` reports the fraction of matched swap frames whose
  cosine similarity to the original is **below** T, averaged by video, subject,
  and fold. T must be calibrated independently for this exact encoder, image
  preprocessing and matched-frame verification protocol. The script does not
  calibrate or validate T and this fraction is not a re-identification rate.
- `--identity-ni-margin M` performs a one-sided, subject-bootstrap
  noninferiority assessment on mean matched-frame distance: model 2 minus
  model 1 must have a 95% lower bound strictly greater than `-M`. M is the
  largest acceptable loss of distance, in cosine-distance units, and must be
  chosen and justified **before** reviewing the results. A failed assessment
  is inconclusive and does not by itself prove inferiority. This assessment
  is separate from, and not corrected together with, the other comparisons.

For example, add `--identity-threshold T --identity-ni-margin M` with numeric,
independently justified values in place of T and M. Thresholds for different
encoders or template protocols are not interchangeable. Neither option changes
the model's distance or the usual two-sided comparison between the models.
The analysis uses the same NetArc embeddings used in training, generated face
crops rather than final composited frames, and no target embedding; a held-out
recognizer and an attack on final images are still needed to assess privacy.
