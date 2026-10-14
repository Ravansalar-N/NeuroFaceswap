import os
import glob
import json
import shutil
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from moviepy import AudioFileClip, VideoFileClip
from util.add_watermark import watermark_image
# from models.projected_model import fsModel
from models.models import create_model
from parsing_model.model import BiSeNet
from insightface_func.face_detect_crop_single import Face_detect_crop
from util.reverse2original import reverse2wholeimage
import onnxruntime as ort
from torchvision import transforms
from options.train_options import TrainOptions
from tqdm import tqdm
import subprocess
import random
import shutil

ort.set_default_logger_severity(3)  # 0=VERBOSE, 1=INFO, 2=WARNING, 3=ERROR, 4=FATAL
def _totensor(array):
    tensor = torch.from_numpy(array)
    img = tensor.transpose(0, 1).transpose(0, 2).contiguous()
    return img.float().div(255)

def video_swap(video_path, id_vetor, swap_model, detect_model, parsing_net, save_path, no_simswaplogo = True):
    
    temp_results_dir='./temp_results'
    crop_size=224

    video_forcheck = VideoFileClip(video_path)
    if video_forcheck.audio is None:
        no_audio = True
    else:
        no_audio = False

    del video_forcheck

    if not no_audio:
        video_audio_clip = AudioFileClip(video_path)

    video = cv2.VideoCapture(video_path)
    logoclass = watermark_image('./simswaplogo/simswaplogo.png')
    ret = True
    frame_index = 0

    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    # video_WIDTH = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))

    # video_HEIGHT = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fps = video.get(cv2.CAP_PROP_FPS)
    # print(f'fps = {fps}')
    if  os.path.exists(temp_results_dir):
            shutil.rmtree(temp_results_dir)

    metrics = {'pau_real': [], 'pau_fake': [], 'pau_loss': [], 'agr': []}
    # while ret:
    for frame_index in range(frame_count): 
        ret, frame = video.read()
        if  ret:
            detect_results = detect_model.get(frame,crop_size)

            if detect_results is not None:
                # print(frame_index)
                if not os.path.exists(temp_results_dir):
                        os.mkdir(temp_results_dir)
                frame_align_crop_list = detect_results[0]
                frame_mat_list = detect_results[1]
                swap_result_list = []
                frame_align_crop_tenor_list = []
                for frame_align_crop in frame_align_crop_list:

                    # BGR TO RGB
                    # frame_align_crop_RGB = frame_align_crop[...,::-1]
                    # frame_align_crop = (frame_align_crop - 0.5) * 2 
                    frame_align_crop_tenor = _totensor(cv2.cvtColor(frame_align_crop,cv2.COLOR_BGR2RGB))[None,...].cuda()
                    # print(f'img_fake range:{frame_align_crop_tenor.min()}, {frame_align_crop_tenor.max()}')
                    frame_align_crop_tenor_for_model = (frame_align_crop_tenor * 2.0) - 1.0
                    loss, swap_result = swap_model(None, frame_align_crop_tenor_for_model, None, id_vetor, mode='test')
                    cv2.imwrite(os.path.join(temp_results_dir, 'frame_{:0>7d}.jpg'.format(frame_index)), frame)
                    swap_result_list.append(swap_result[0])
                    frame_align_crop_tenor_list.append(frame_align_crop_tenor)

                    

                reverse2wholeimage(frame_align_crop_tenor_list,swap_result_list, frame_mat_list, crop_size, frame, logoclass,\
                        os.path.join(temp_results_dir, 'frame_{:0>7d}.jpg'.format(frame_index)),no_simswaplogo, \
                        pasring_model=parsing_net, use_mask=True, norm = swap_model.spNorm)

                metrics['pau_real'].append(loss['pau_real'])
                metrics['pau_fake'].append(loss['pau_fake'])
                metrics['agr'].append(loss['pau_agreement'])
                metrics['pau_loss'].append(loss['per_au_loss'])

            else:
                print(f'frame {frame_index} not detected')
                if not os.path.exists(temp_results_dir):
                    os.mkdir(temp_results_dir)
                frame = frame.astype(np.uint8)
                if not no_simswaplogo:
                    frame = logoclass.apply_frames(frame)
                cv2.imwrite(os.path.join(temp_results_dir, 'frame_{:0>7d}.jpg'.format(frame_index)), frame)
        else:
            break

    video.release()

    # image_filename_list = []
    path = os.path.join(temp_results_dir,'*.jpg')
    image_filenames = sorted(glob.glob(path))
    # print(image_filenames[0])

    first_frame = cv2.imread(image_filenames[0])
    height, width, channels = first_frame.shape

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 'mp4v' or 'XVID'
    out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))

    # Write all frames
    for img_path in image_filenames:
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"Warning: {img_path} could not be read.")
            continue
        out.write(frame)

    # Release everything
    out.release()
    # print(f"Video saved to {save_path}")
    return metrics

def extract_aus_openface(
    in_dir,
    out_dir,
    openface_bin="/home/fatemeh/PD-face/OpenFace/build/bin/FeatureExtraction",
    video_exts=(".mp4"),
    overwrite=True,
    no_vis=True,
    scale=0.5
    ):
    os.makedirs(out_dir, exist_ok=True)

    videos = sorted([
        f for f in os.listdir(in_dir)
        if f.lower().endswith(video_exts)
    ])

    if not videos:
        print("No videos found in:", in_dir)
        return

    for video in tqdm(videos, desc="Extracting AUs", unit="video"):
        in_video = os.path.join(in_dir, video)
        base = os.path.splitext(video)[0]
        out_csv = os.path.join(out_dir, base + ".csv")

        if os.path.exists(out_csv) and not overwrite:
            continue

        cmd = [
            openface_bin,
            "-f", in_video,
            "-aus",
            "-out_dir", out_dir
        ]

        if no_vis:
            cmd.append("-no_vis")

        if scale is not None:
            cmd += ["-scale", str(scale)]

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    print("✔ AU extraction completed")


def Eval_video(opt):
    model = create_model(opt)
    model.eval()

    app = Face_detect_crop(name="buffalo_l", root="./insightface_func/models")
    app.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode="None")
    
    parseNet = BiSeNet(n_classes=19)
    parseNet.cuda()
    save_pth = os.path.join('./parsing_model/checkpoint', '79999_iter.pth')
    parseNet.load_state_dict(torch.load(save_pth))
    parseNet.eval()

    # root_dir = '../UT_data_test_videos'
    root_dir = opt.root_video
    sample_dir = './video_samples'
    os.makedirs(sample_dir, exist_ok=True)
    
    id_image_path1 = './id_imgs/m5.png'
    id_image_path2 = './id_imgs/f2.png'

    output_root = f'{opt.out_root}/{opt.run_name}'
    os.makedirs(output_root, exist_ok=True)

    video_log_path = os.path.join(output_root, "video_log.json")
    if not os.path.exists(video_log_path):
        with open(video_log_path, "w") as f:
            json.dump([], f)

    

    id_paths = {
        "id_m": id_image_path1,
        "id_f": id_image_path2
    }

    id_latents = {}
    for k, path in id_paths.items():
        img_id = cv2.imread(path)
        img_id_crop, _ = app.get(img_id, 224) 
        img_id_tensor = _totensor(cv2.cvtColor(img_id_crop[0], cv2.COLOR_BGR2RGB)).unsqueeze(0).cuda()
        latent_id = model.ID_latent(img_id_tensor)
        id_latents[k] = latent_id

    if not os.listdir(sample_dir):
        subject_list = [f for f in os.listdir(root_dir) if not f.lower().endswith((".csv"))]
        for sbj in subject_list:
            subject_path = os.path.join(root_dir, sbj)

            videos = [f for f in os.listdir(subject_path) if f.lower().endswith((".mp4"))]
            video = random.choice(videos)
            
            video_path = os.path.join(subject_path, video)
            video_name = os.path.splitext(video)[0]
            csv_path = os.path.join(subject_path, f'{video_name}.csv')
            shutil.copy2(video_path, sample_dir)
            shutil.copy2(csv_path, sample_dir)
    # males = ['HC-S05-E03', 'PD-S02-E11', 'PD-S54-E10', 'PD-S58-E07', 'HC-S03-E01']
    
    video_list = [f for f in os.listdir(sample_dir) if f.lower().endswith((".mp4"))]
    log_total = {'agr': 0, 'pau_loss': 0, 'corr': 0, 'agr_45': 0, 'loss_45': 0, 'corr_45': 0}
    video_log = {}
    
    for video in tqdm(video_list, desc='Evaluating videos'):
        video_name = os.path.splitext(video)[0]
        id_latent = id_latents['id_m']
        video_path = os.path.join(sample_dir, video)
        # if video_name in males:
        #     id_latent = id_latents['id_m']
        # else:
        #     id_latent = id_latents['id_f']
        save_path = os.path.join(output_root, f"{video_name}.mp4")
        metrics = video_swap(video_path, id_latent, model, app, parseNet, save_path)
        loss = np.mean(np.array(metrics['pau_loss']), axis=0)
        agr = np.mean(np.array(metrics['agr']), axis=0)
        corr_list = []
        x = np.array(metrics['pau_real'])
        y = np.array(metrics['pau_fake'])
        # print(loss.shape)
        # print(agr.shape)
        for i in range(25):
            if np.std(x[:,0, i]) > 1e-6 and np.std(y[:,0, i]) > 1e-6:
                c = np.corrcoef(x[:,0, i], y[:,0, i])[0, 1]
            else:
                c = 0.0
            corr_list.append(float(c))
        
        video_log[video_name] = {'loss': loss.tolist(), 'agr': agr.tolist(), 'corr': corr_list}
        log_total['pau_loss'] += loss
        log_total['agr'] += agr
        log_total['corr'] += np.array(corr_list)


    extract_aus_openface(in_dir=output_root, out_dir=output_root, openface_bin=opt.openface_bin)
    
    openface_aus = sorted([
        f for f in os.listdir(sample_dir)
        if f.endswith(".csv") and os.path.exists(os.path.join(output_root, f) and not f.startswith('test_features'))
        ])
    

    for vid in tqdm(openface_aus, desc='Evaluating AU45'):
        video_name = os.path.splitext(vid)[0]

        df_orig = pd.read_csv(os.path.join(sample_dir, vid))
        df_swap = pd.read_csv(os.path.join(output_root, vid))

        min_len = min(len(df_orig), len(df_swap))
        
        x_r = df_orig['AU45_r'].values[:min_len]
        y_r = df_swap['AU45_r'].values[:min_len]
        if np.std(x_r) > 1e-6 and np.std(y_r) > 1e-6:
            corr = float(np.corrcoef(x_r, y_r)[0, 1])
        else:
            corr = 0.0

        delta_au = torch.tensor(y_r - x_r, dtype=torch.float32)
        loss = float(F.smooth_l1_loss(delta_au, torch.zeros_like(delta_au), beta=0.05).item())


        x_c = df_orig['AU45_c'].values[:min_len]
        y_c = df_swap['AU45_c'].values[:min_len]
        agr = float(np.mean(y_c == x_c))

        video_log[video_name]['agr_45'] = agr
        video_log[video_name]['loss_45'] = loss
        video_log[video_name]['corr_45'] = corr

        log_total['agr_45'] += agr
        log_total['loss_45'] += loss
        log_total['corr_45'] += corr

    # n = len(video_list)
    n = len(video_list)
    
    video_log['total'] = {
        'agr': (log_total['agr']/n).tolist(),
        'pau_loss': (log_total['pau_loss']/n).tolist(),
        'corr': (log_total['corr']/n).tolist(),
        'agr_45': float(log_total['agr_45']/n),
        'loss_45': float(log_total['loss_45']/n),
        'corr_45': float(log_total['corr_45']/n)
    }

    with open(video_log_path, "w") as f:
        json.dump(video_log, f, indent=4)

    print(f"Results successfully logged to {video_log_path}")


if __name__ == '__main__':
    root_dir = '../UT_data/test'
    openface_bin = "/home/fatemeh/PD-face/OpenFace/build/bin/FeatureExtraction"
    subject_list = [f for f in os.listdir(root_dir) if not f.lower().endswith((".csv"))]
    
    for sbj in tqdm(subject_list, desc='Extracting OpenFace AUs'):
        subject_path = os.path.join(root_dir, sbj)
        extract_aus_openface(in_dir=subject_path, out_dir=subject_path)