"""
pd_features.py + active-window families.  Same definitions as your video_features (smooth=3, var7 = var of 7-lag diff,
lvl, std, amp = p90 of window p95-p5, vel = mean |d1|, act = frac > act_thr), plus 'active-only' copies:
   avar7, alvl, astd, aamp, avel, aact   -> columns AU_a<fam>_<i>
Active windows = windows (win/stride) whose motion is >= quantile q (default 0.75) of the REAL video's windows.
For swap videos pass --mask_dir <real dir>: the SAME windows are used (exact pairing; frames truncated to min length).
Without --mask_dir the mask comes from the video itself (use that for real/train).
Usage:
  python pd_features_active.py --npy_dir ../UT_data/test --out_csv real_test_act.csv
  python pd_features_active.py --npy_dir <TRAIN_NPY_DIR> --out_csv train_act.csv
  python pd_features_active.py --npy_dir output/aus/au0_w_s1 --mask_dir ../UT_data/test --out_csv swap_s1_act.csv
"""
import argparse, os, re
import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter1d

NAME_RE = re.compile(r'((?:PD|HC)-S\d+)-(E\d+)')

def parse_name(n):
    m = NAME_RE.search(n); return (None, None) if m is None else (m.group(1), m.group(2))

def prep(au, smooth):
    au = np.asarray(au, dtype=np.float64)
    return uniform_filter1d(au, size=smooth, axis=0, mode='nearest') if smooth and smooth > 1 else au

def win_motion(au, win, stride):
    d1 = np.abs(np.diff(au, axis=0)); st = list(range(0, len(au) - win + 1, stride))
    return st, np.array([d1[s:s + win - 1].mean() for s in st]), d1

def video_features(au, win=50, stride=25, act_thr=0.3, motion_thr=0.0015, smooth=3, min_frames=60,
                   mask_au=None, q=0.75):
    au = np.asarray(au, dtype=np.float64)
    if mask_au is not None:
        T = min(len(au), len(mask_au)); au = au[:T]; mask_au = np.asarray(mask_au, dtype=np.float64)[:T]
    T, A = au.shape
    if T < max(min_frames, win): return None
    au = prep(au, smooth)
    d1 = np.abs(np.diff(au, axis=0)); d7 = au[7:] - au[:-7]
    starts, motion_w, _ = win_motion(au, win, stride)
    amp_w = np.stack([np.percentile(au[s:s+win], 95, 0) - np.percentile(au[s:s+win], 5, 0) for s in starts])
    active = motion_w > motion_thr
    f = {}
    for i in range(A):
        f[f'AU_var7_{i}'] = float(np.var(d7[:, i])); f[f'AU_lvl_{i}'] = float(au[:, i].mean())
        f[f'AU_std_{i}'] = float(au[:, i].std());    f[f'AU_amp_{i}'] = float(np.percentile(amp_w[:, i], 90))
        f[f'AU_vel_{i}'] = float(d1[:, i].mean());   f[f'AU_act_{i}'] = float((au[:, i] > act_thr).mean())
    f['GL_motion_p50'] = float(np.median(motion_w)); f['GL_motion_p90'] = float(np.percentile(motion_w, 90))
    f['GL_expressivity'] = float(au.std(0).mean())
    f['GL_motion_burst'] = float(np.percentile(motion_w, 90) / (np.median(motion_w) + 1e-8))
    for t in (0.0010, 0.0015, 0.0020, 0.0030):
        f[f'GL_active_{int(round(t*1e4))}'] = float((motion_w > t).mean())
    f['active_frac'] = float(active.mean()); f['n_frames'] = int(T)

    # ---- active-window copies (mask from real/mask_au, else from this video) ----
    mw = motion_w if mask_au is None else win_motion(prep(mask_au, smooth), win, stride)[1]
    sel = [i for i, m in enumerate(mw) if m >= np.quantile(mw, q)]
    W = []
    for i in sel:
        s = starts[i]; w = au[s:s+win]; dd = w[7:] - w[:-7]
        W.append((np.var(dd, 0), w.mean(0), w.std(0), np.percentile(w, 95, 0) - np.percentile(w, 5, 0),
                  np.abs(np.diff(w, axis=0)).mean(0), (w > act_thr).mean(0)))
    names = ['avar7', 'alvl', 'astd', 'aamp', 'avel', 'aact']
    for j, nm in enumerate(names):
        v = np.stack([x[j] for x in W])
        v = np.percentile(v, 90, 0) if nm == 'aamp' else v.mean(0)
        for i in range(A): f[f'AU_{nm}_{i}'] = float(v[i])
    f['n_active_win'] = len(sel); f['n_win'] = len(starts)
    return f

def index_npy(d):
    out = {}
    for r, _, fs in os.walk(d):
        for x in fs:
            if x.endswith('.npy') and not x.endswith('_id.npy'): out[os.path.splitext(x)[0]] = os.path.join(r, x)
    return out

def build_table(npy_dir, mask_dir=None, **kw):
    V = index_npy(npy_dir); M = index_npy(mask_dir) if mask_dir else None
    rows, skipped = [], []
    for name, p in sorted(V.items()):
        sid, task = parse_name(name)
        if sid is None or (M is not None and name not in M): skipped.append(name); continue
        mk = np.load(M[name]) if M else None
        f = video_features(np.load(p), mask_au=mk, **kw)
        if f is None: skipped.append(name); continue
        rows.append({'name': name, 'subject_id': sid, 'task': task, 'label': 1 if sid.startswith('PD') else 0, **f})
    if skipped: print(f'skipped {len(skipped)}: {skipped[:5]}...')
    return pd.DataFrame(rows)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--npy_dir', required=True); ap.add_argument('--out_csv', required=True)
    ap.add_argument('--mask_dir', default=None)
    ap.add_argument('--win', type=int, default=50); ap.add_argument('--stride', type=int, default=25)
    ap.add_argument('--motion_thr', type=float, default=0.0015); ap.add_argument('--q', type=float, default=0.75)
    a = ap.parse_args()
    df = build_table(a.npy_dir, a.mask_dir, win=a.win, stride=a.stride, motion_thr=a.motion_thr, q=a.q)
    if df.empty: raise SystemExit('no videos matched')
    os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    print(f'{len(df)} videos, {df.subject_id.nunique()} subjects -> {a.out_csv}; '
          f'mean active windows {df.n_active_win.mean():.1f}/{df.n_win.mean():.1f}')
