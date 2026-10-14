import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models.models import create_model
from insightface_func.face_detect_crop_single import Face_detect_crop

import onnxruntime as ort
from options.train_options import TrainOptions
from tqdm import tqdm

ort.set_default_logger_severity(3)  # 0=VERBOSE, 1=INFO, 2=WARNING, 3=ERROR, 4=FATAL
def _totensor(array):
    tensor = torch.from_numpy(array)
    img = tensor.transpose(0, 1).transpose(0, 2).contiguous()
    return img.float().div(255)


# def video_AU(video_path, swap_model, detect_model, latent_id, crop_size=224, swap=True):
#     """
#     استخراج ماتریس AUها برای فریم‌های ویدیو.
#     خروجی: آرایه نامپای دو بعدی با شکل (num_detected_frames, 25)
#     """
#     video = cv2.VideoCapture(video_path)
#     frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    
#     au_list = []
    
#     for frame_index in range(frame_count): 
#         ret, frame = video.read()
#         if not ret:
#             break
            
#         detect_results = detect_model.get(frame, crop_size)

#         if detect_results is not None and len(detect_results[0]) > 0:
#             frame_align_crop_list = detect_results[0]
            
#             # در صورتی که چهره اصلی در فریم باشد (معمولاً اولین چهره)
#             frame_align_crop = frame_align_crop_list[0]

#             frame_tensor = _totensor(cv2.cvtColor(frame_align_crop, cv2.COLOR_BGR2RGB))[None, ...].cuda() #(0,1)
#             frame_tensor_for_model = (frame_tensor * 2.0) - 1.0  #(-1,1)

#             if swap:
#                 fake_tensor = swap_model.netG.forward(frame_tensor_for_model, latent_id) #(0,1)
#                 frame_tensor_for_AU = swap_model.spNorm(fake_tensor)
#             else:
#                 frame_tensor_for_AU = swap_model.spNorm(frame_tensor)

#             with torch.no_grad():
#                 # اصلاح به [:25] برای گرفتن 25 اکشن‌یونیت اول و انتقال به CPU
#                 au_vector = swap_model.netAU(frame_tensor_for_AU)[:, :25].detach()
#                 au_list.append(au_vector.squeeze(0).cpu().numpy())

#         else:
#             # چهره در این فریم شناسایی نشد
#             continue

#     video.release()

#     if len(au_list) == 0:
#         return np.empty((0, 25), dtype=np.float32)

#     return np.vstack(au_list)  # خروجی نهایی: شکل (N_frames, 25)
def process_batch(frames, au_list, swap_model, latent_id, swap):
    # تبدیل لیست فریم‌ها به یک تنسور واحد و انتقال به GPU
    batch_tensor = torch.stack(frames).cuda() # Shape: (B, 3, H, W)
    batch_tensor = (batch_tensor * 2.0) - 1.0

    with torch.no_grad():
        if swap:
            # تکرار latent_id به تعداد Batch
            latent_batch = latent_id.repeat(batch_tensor.size(0), 1)
            fake_tensor = swap_model.netG(batch_tensor, latent_batch)
            frame_for_AU = swap_model.spNorm(fake_tensor)
        else:
            frame_for_AU = swap_model.spNorm(batch_tensor)

        au_vectors = swap_model.netAU(frame_for_AU)[:, :25]
        au_list.append(au_vectors.cpu().numpy())

def video_AU(video_path, swap_model, detect_model, latent_id, batch_size=32, crop_size=224, swap=True):
    video = cv2.VideoCapture(video_path)
    au_list = []
    pending_frames = []

    while True:
        ret, frame = video.read()
        if not ret:
            break
            
        detect_results = detect_model.get(frame, crop_size)
        if detect_results is not None and len(detect_results[0]) > 0:
            # پیش‌پردازش فریم و تبدیل به تنسور
            frame_align_crop = detect_results[0][0]
            frame_tensor = _totensor(cv2.cvtColor(frame_align_crop, cv2.COLOR_BGR2RGB))
            pending_frames.append(frame_tensor)

        # وقتی تعداد فریم‌ها به حد Batch رسید یا ویدیو تمام شد، پردازش روی GPU
        if len(pending_frames) == batch_size:
            process_batch(pending_frames, au_list, swap_model, latent_id, swap)
            pending_frames = []

    # پردازش فریم‌های باقی‌مانده آخر ویدیو
    if len(pending_frames) > 0:
        process_batch(pending_frames, au_list, swap_model, latent_id, swap)

    video.release()
    return np.vstack(au_list) if au_list else np.empty((0, 25), dtype=np.float32)


def video_AU_feature(input_root, output_root, model, app, latent_id=None, swap=True):
    out_csv = os.path.join(output_root, 'test_features.csv')
    label_dict = {'HC': 0, 'PD': 1}

    rows = []
    subjects = [f for f in os.listdir(input_root) if not f.lower().endswith((".csv"))]
    # print(subjects)
    for sbj in tqdm(subjects, desc='Extracting AU features'):
        sbj_path = os.path.join(input_root, sbj)
        video_list = [f for f in os.listdir(sbj_path) if f.lower().endswith((".mp4"))]

        for video in video_list:
            video_name = os.path.splitext(video)[0]
            video_path = os.path.join(sbj_path, video)

            au_arr = video_AU(video_path,  model, app, latent_id=latent_id, swap=swap)
            d = au_arr[7:, :] - au_arr[:-7, :]
            var = np.var(d, axis=0)  
            label = video_name.split('-')[0]
            row = {
                'name': video_name,
                'label': label_dict[label]
            }

            for i, v in enumerate(var):
                row[f'AU_var_{i}'] = float(v)

            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}")

def extract_AU_features(opt):
    # opt = TrainOptions().parse()
    # root_dir='../UT_data/test'
    root_dir = opt.root_video
    id_path = './id_imgs/m5.png'
    model = create_model(opt)
    model.eval()

    app = Face_detect_crop(name="buffalo_l", root="./insightface_func/models")
    app.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode="None")


    # for root_dir in ['../UT_data/train', '../UT_data/test']:
    #     video_AU_feature(root_dir, root_dir, model, app, swap=False)


    # root_dir = '../UT_data/test'
    # id_path = './id_imgs/m5.png'
    img_id = cv2.imread(id_path)
    img_id_crop, _ = app.get(img_id, 224) 
    img_id_tensor = _totensor(cv2.cvtColor(img_id_crop[0], cv2.COLOR_BGR2RGB)).unsqueeze(0).cuda()
    latent_id = model.ID_latent(img_id_tensor)

    output_root = f'{opt.out_root}/{opt.run_name}'
    os.makedirs(output_root, exist_ok=True)
    video_AU_feature(root_dir, output_root, model, app, latent_id=latent_id, swap=opt.pd_analysis_for_swap)


    # opt.which_epoch = 100
    # opt.phase = 'test'

    # for s in [1]:
    #     for f in ['feat', 'rec', 'id', 'au']:
    #         opt.run_name = f'pcgrad_{f}0_s{s}'
    #         opt.load_pretrain = f'./checkpoints/finetune/{opt.run_name}'
            
    #         model = create_model(opt)
    #         model.eval()
    #         print(opt.run_name)
    #         output_root = f'./output/test_samples/{opt.run_name}'
    #         os.makedirs(output_root, exist_ok=True)
    #         video_AU_feature(root_dir, output_root, model, app, latent_id=latent_id, swap=True)

    #     opt.run_name = f'pcgrad_s{s}'
    #     opt.load_pretrain = f'./checkpoints/finetune/{opt.run_name}'
        
    #     model = create_model(opt)
    #     model.eval()
    #     print(opt.run_name)
    #     output_root = f'./output/test_samples/{opt.run_name}'
    #     os.makedirs(output_root, exist_ok=True)
    #     video_AU_feature(root_dir, output_root, model, app, latent_id=latent_id, swap=True)

if __name__ == '__main__':
    opt         = TrainOptions().parse()
    os.makedirs(opt.out_root, exist_ok=True)

    extract_AU_features(opt)
'''for s in [4, 5]:
    for f in [0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6, 1.8, 2, 3, 4]:
        opt.run_name = f'auMix4d_f{f}_s{s}-feat2-id10-rec15-G1'
        opt.load_pretrain = f'./checkpoints/finetune/{opt.run_name}'
        
        model = create_model(opt)
        model.eval()
        print(opt.run_name)
        output_root = f'./output/test_samples/{opt.run_name}'
        os.makedirs(output_root, exist_ok=True)
        video_AU_feature(root_dir, output_root, model, app, latent_id=latent_id, swap=True)

    for m in [f'auMix4d_feat0_s{s}-id10-rec15-G1', 
            f'auMix4d_rec0_s{s}-feat2-id10-G1', 
            f'au0_s{s}-feat2-id10-rec15-G1', 
            f'auMix4d-id0_s{s}-feat2-rec15-G1']:
        opt.run_name = m
        opt.load_pretrain = f'./checkpoints/finetune/{opt.run_name}'
        model = create_model(opt)
        model.eval()

        output_root = f'./output/test_samples/{opt.run_name}'
        os.makedirs(output_root, exist_ok=True)
        video_AU_feature(root_dir, output_root, model, app, latent_id=latent_id, swap=True)

'''


        
        