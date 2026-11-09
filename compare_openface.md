# OpenFace paired fold comparison

Run from the project root:

```bash
python compare_openface.py --models base f1_wall --num-folds 5 \
  --iterations 10000 --out-dir results/openface_base_vs_f1
```

Input files are `video_samples/foldN/<clip>.csv` and
`output/test_samples/<model>_foldN/<clip>.csv`. Inputs must be OpenFace CSVs
with unique frame numbers, confidence, success and intensity columns named
`AU##_r`; subjects and tasks are parsed from `PD-Sxx-Exx` or `HC-Sxx-Exx`.
The first and second model are compared in that order; `difference` is always
second minus first for model comparisons.

Each analysis uses only frame numbers shared by real and both models and
requires success=1, confidence >=0.8 and finite values for all common AU
intensities across all three. These settings can be changed with
`--confidence` and `--min-frames`. Motion and lag-7 metrics require consecutive
valid frame numbers; missing frames are never compressed or bridged. Active
windows must consist entirely of valid consecutive frames. The real video's
motion selects the top quartile among valid windows, shared by both swaps.
See `--win`, `--stride`, and `--active-quantile`. AU intensities are on the
OpenFace 0-5 scale. The `act` and `aact` families report fraction of frames
with intensity >=1, not the OpenFace binary AU classifier. Window amplitude
uses p95 minus p5 and the 90th percentile across windows. No smoothing is
applied. Thus these measurements are not directly equivalent to values from
`pd_features_active.py`, which uses NetAU and different scales/processing.

For real-versus-swap, `per_au_comparisons.csv` includes signed feature changes
in original intensity-derived units. `real_value` and `swap_value` name the
estimates and `comparison` identifies the swap model. The file also compares
the models' absolute feature errors normalized by the standard deviation of
real clip features in the other selected folds. `family_summary_PD.csv`
averages normalized errors across available AU/video observations per PD
subject, then weights folds equally. `fold_summary_PD.csv` gives the same
quantities separately by fold. `clip_features.csv` preserves the paired input
features and `coverage_and_methods.json` records exclusions and settings.

Confidence intervals use paired subject bootstrap within fold and diagnosis;
paired sign-flip permutation tests assess differences. P-values are adjusted
by Benjamini-Hochberg separately per analysis domain and cohort (and across
all AU-family tests within that group); intervals are not multiplicity-adjusted.
The conclusions condition on the fitted fold models; they do not quantify
training-run variability. OpenFace failure patterns, scaling based on the
common analyzed clips, AU correlations and AU detection accuracy can affect
interpretation. Changes in these proxy features do not establish clinical
preservation of Parkinson symptoms. This script does not produce a PD/HC
classifier or AUC. Identity vectors are not an OpenFace output and are not
recomputed here.
