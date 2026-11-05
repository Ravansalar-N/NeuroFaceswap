import os
import json
import shutil
import tempfile
import subprocess
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import onnxruntime as ort
from tqdm import tqdm
from util.add_watermark import watermark_image
from models.models import create_model
from parsing_model.model import BiSeNet
from insightface_func.face_detect_crop_single import Face_detect_crop
from util.reverse2original import reverse2wholeimage

ort.set_default_logger_severity(3)

CROP = 224
BATCH = 16        # fixed max batch size fed to netG / netAU / netArc
LOGO = './simswaplogo/simswaplogo.png'


def _totensor(array):
    t = torch.from_numpy(array)
    return t.transpose(0, 1).transpose(0, 2).contiguous().float().div(255)


def _arc(swap_model, t):
    t = swap_model.spNorm(F.interpolate(t, size=(112, 112)))
    return F.normalize(swap_model.netArc(t), p=2, dim=1)


@torch.no_grad()
def _run_chunk(x, swap_model, latent_id, need_au, need_id):
    lat = latent_id.repeat(x.size(0), 1)
    fake = swap_model.netG(x * 2.0 - 1.0, lat)          # [0,1] as in the original code
    au_f = swap_model.netAU(swap_model.spNorm(fake))[:, :25].cpu().numpy()
    id_f = _arc(swap_model, fake).cpu().numpy()
    au_r = swap_model.netAU(swap_model.spNorm(x))[:, :25].cpu().numpy() if need_au else None
    id_r = _arc(swap_model, x).cpu().numpy() if need_id else None
    return fake, au_r, au_f, id_r, id_f


def run_batch(crops, swap_model, latent_id, need_au=True, need_id=True, bs=BATCH):
    """crops: list of (3,H,W) tensors in [0,1], processed in chunks of at most bs.
    Returns fake (N,3,H,W) on GPU, au_real, au_fake, id_real, id_fake (numpy).
    au_real is None unless need_au; id_real is None unless need_id."""
    x_all = torch.stack(crops).cuda()
    fakes, a_r, a_f, i_r, i_f = [], [], [], [], []
    for s in range(0, x_all.size(0), bs):
        fake, ar, af, ir, if_ = _run_chunk(x_all[s:s + bs], swap_model, latent_id, need_au, need_id)
        fakes.append(fake)
        a_f.append(af)
        i_f.append(if_)
        if need_au:
            a_r.append(ar)
        if need_id:
            i_r.append(ir)
    cat = lambda l: np.concatenate(l, 0) if l else None
    return torch.cat(fakes, 0), cat(a_r), cat(a_f), cat(i_r), cat(i_f)


def _write_video(paths, save_path, fps):
    first = cv2.imread(paths[0])
    h, w = first.shape[:2]
    out = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for p in paths:
        out.write(cv2.imread(p))
    out.release()


def real_paths_for(clip_prefix):
    """(AU path, ID path) of the REAL clip, inside clip_dir. AU files already exist there."""
    return clip_prefix + '.npy', clip_prefix + '_id.npy'


def swap_clip(video_path, latent_id, swap_model, detect_model, parsing_net,
              out_prefix, clip_prefix, need_au=True, need_id=True, n_frames=30, start='mid', no_simswaplogo=True):
    """Swap n_frames CONSECUTIVE frames of one video.
    Saved next to the swap outputs (out_prefix):
        .mp4 (swapped clip), .npy (AU swap), _id.npy (swap ArcFace), _frames.npy (source frame indices).
    Saved next to the real clip (clip_prefix), each only if missing (need_au / need_id):
        <name>.npy (real AU), <name>_id.npy (real ArcFace). Existing files are never overwritten.
    The real video is NOT re-saved (it already is the clip in clip_dir).
    Frames without a detected face stay unswapped and get NaN rows,
    so every array has exactly n_read rows aligned with the clip."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = min(n_frames, total)
    s = max(0, (total - n) // 2) if start == 'mid' else int(start)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s)

    logo = watermark_image(LOGO)
    tmp = tempfile.mkdtemp(prefix='clip_')
    frames, crops, mats, det_idx = [], [], [], []
    try:
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
            res = detect_model.get(frame, CROP)
            if res is not None and len(res[0]) > 0:
                crops.append(_totensor(cv2.cvtColor(res[0][0], cv2.COLOR_BGR2RGB)))
                mats.append(res[1][0])      # first face only
                det_idx.append(i)
        cap.release()
        n_read = len(frames)
        if n_read == 0:
            return None

        au_f = np.full((n_read, 25), np.nan, np.float32)
        id_f = np.full((n_read, 512), np.nan, np.float32)
        au_r = np.full((n_read, 25), np.nan, np.float32)
        id_r = np.full((n_read, 512), np.nan, np.float32)

        swapped_paths = []
        for i, fr in enumerate(frames):
            p = os.path.join(tmp, f's_{i:05d}.jpg')
            cv2.imwrite(p, fr)
            swapped_paths.append(p)

        if crops:
            fake, a_r, a_f, i_r, i_f = run_batch(crops, swap_model, latent_id, need_au, need_id)
            di = np.array(det_idx)
            au_f[di], id_f[di] = a_f, i_f
            if need_au:
                au_r[di] = a_r
            if need_id:
                id_r[di] = i_r
            for k, i in enumerate(det_idx):
                # same call pattern as the original per-frame code (lists of one face)
                reverse2wholeimage([crops[k][None].cuda()], [fake[k]], [mats[k]], CROP, frames[i], logo,
                                   swapped_paths[i], no_simswaplogo,
                                   pasring_model=parsing_net, use_mask=True, norm=swap_model.spNorm)

        _write_video(swapped_paths, out_prefix + '.mp4', fps)
        np.save(out_prefix + '.npy', au_f)
        np.save(out_prefix + '_id.npy', id_f)
        p_au, p_id = real_paths_for(clip_prefix)
        if need_au:
            np.save(p_au, au_r)
        else:
            n_ex = np.load(p_au, mmap_mode='r').shape[0]
            if n_ex != n_read:
                print(f'WARNING: {p_au} has {n_ex} rows but clip has {n_read} frames')
        if need_id:
            np.save(p_id, id_r)
        # written last: marks the swap run as complete (used by resume)
        np.save(out_prefix + '_frames.npy', np.arange(s, s + n_read))

        return dict(start=s, n_read=n_read, n_detected=len(crops))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def extract_aus_openface(in_dir, out_dir, openface_bin, overwrite=False, scale=0.5):
    os.makedirs(out_dir, exist_ok=True)
    vids = sorted(f for f in os.listdir(in_dir) if f.lower().endswith('.mp4'))
    for v in tqdm(vids, desc='OpenFace', unit='clip'):
        out_csv = os.path.join(out_dir, os.path.splitext(v)[0] + '.csv')
        if os.path.exists(out_csv) and not overwrite:
            continue
        cmd = [openface_bin, '-f', os.path.join(in_dir, v), '-aus', '-out_dir', out_dir, '-no_vis']
        if scale is not None:
            cmd += ['-scale', str(scale)]
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            print('OpenFace failed:', v)


def Eval_video(opt):
    model = create_model(opt)
    model.eval()

    app = Face_detect_crop(name="buffalo_l", root="./insightface_func/models")
    app.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode="None")

    parse_net = BiSeNet(n_classes=19).cuda()
    parse_net.load_state_dict(torch.load(os.path.join(
        './parsing_model/checkpoint', '79999_iter.pth')))
    parse_net.eval()

    id_img = cv2.imread('./id_imgs/m5.png')
    crop_id, _ = app.get(id_img, CROP)
    id_t = _totensor(cv2.cvtColor(crop_id[0], cv2.COLOR_BGR2RGB)).unsqueeze(0).cuda()
    latent_id = model.ID_latent(id_t)

    out_root = f'{opt.out_root}/{opt.run_name}'
    os.makedirs(out_root, exist_ok=True)

    # cached clips of this fold's test subjects (built once by make_clips.py)
    clip_dir = opt.clip_dir        # e.g. video_samples/fold2
    jobs = [(os.path.splitext(v)[0].rsplit('-', 1)[0], os.path.join(clip_dir, v), os.path.splitext(v)[0])
            for v in sorted(os.listdir(clip_dir)) if v.lower().endswith('.mp4')]

    log_path = os.path.join(out_root, 'clip_log.json')
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}

    for sbj, vpath, vname in tqdm(jobs, desc='Swapping clips'):
        prefix = os.path.join(out_root, vname)
        clip_prefix = os.path.join(clip_dir, vname)
        p_au, p_id = real_paths_for(clip_prefix)
        need_au = not os.path.exists(p_au)      # each real file checked separately
        need_id = not os.path.exists(p_id)
        # resume: swap done AND nothing missing for the real clip
        if os.path.exists(prefix + '_frames.npy') and not (need_au or need_id):
            continue
        info = swap_clip(vpath, latent_id, model, app, parse_net, prefix, clip_prefix,
                         need_au=need_au, need_id=need_id, n_frames=10**9, start=0)
        log[vname] = dict(subject=sbj, **(info or {'n_read': 0}))
        json.dump(log, open(log_path, 'w'), indent=1)

    extract_aus_openface(clip_dir, clip_dir, opt.openface_bin)
    extract_aus_openface(out_root, out_root, opt.openface_bin)
    print('done:', len(jobs), 'videos')
