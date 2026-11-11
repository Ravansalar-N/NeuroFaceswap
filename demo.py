"""Swap the first detected face in a video using the project's model.

Run from the project root; unrecognized arguments are passed to TrainOptions.
Pass the same model and checkpoint options used by the evaluation run.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import cv2
import torch

from models.models import create_model
from options.train_options import TrainOptions
from parsing_model.model import BiSeNet
from insightface_func.face_detect_crop_single import Face_detect_crop
from util.add_watermark import watermark_image
from util.reverse2original import reverse2wholeimage
import onnxruntime as ort
ort.set_default_logger_severity(3)
CROP = 224


def to_tensor(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div(255)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=True)
    parser.add_argument('--video', required=True, help='Input video path')
    parser.add_argument('--identity', default='./id_imgs/m5.png', help='Reference face image')
    parser.add_argument('--output', default='swapped.mp4', help='Output MP4 path')
    parser.add_argument('--parsing-checkpoint', default='./parsing_model/checkpoint/79999_iter.pth')
    parser.add_argument('--logo', default='./simswaplogo/simswaplogo.png')
    parser.add_argument('--show-logo', action='store_true')
    args, remaining = parser.parse_known_args()

    for path in (args.video, args.identity, args.parsing_checkpoint, args.logo):
        if not os.path.isfile(path):
            parser.error(f'File not found: {path}')
    if os.path.abspath(args.video) == os.path.abspath(args.output):
        parser.error('Output must be different from the input video.')
    if not torch.cuda.is_available():
        parser.error('This project requires a CUDA-capable GPU for inference.')

    sys.argv = [sys.argv[0]] + remaining
    opt = TrainOptions().parse()
    model = create_model(opt)
    model.eval()

    detector = Face_detect_crop(name='buffalo_l', root='./insightface_func/models')
    detector.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode='None')
    parsing = BiSeNet(n_classes=19).cuda()
    parsing.load_state_dict(torch.load(args.parsing_checkpoint, map_location='cpu'))
    parsing.eval()
    logo = watermark_image(args.logo)

    identity_image = cv2.imread(args.identity)
    if identity_image is None:
        raise ValueError(f'Could not read identity image: {args.identity}')
    identity_result = detector.get(identity_image, CROP)
    if identity_result is None or len(identity_result[0]) == 0:
        raise ValueError('No face was detected in the identity image.')
    with torch.no_grad():
        latent_id = model.ID_latent(to_tensor(identity_result[0][0]).unsqueeze(0).cuda())

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise ValueError(f'Could not open video: {args.video}')
    writer = None
    count = detected = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or width <= 0 or height <= 0:
            raise ValueError('Could not determine video frame rate or dimensions.')
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        if not writer.isOpened():
            raise ValueError(f'Could not create output video: {args.output}')
        with tempfile.TemporaryDirectory(prefix='swap_demo_') as tmp, torch.no_grad():
            frame_path = os.path.join(tmp, 'frame.png')
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                result = detector.get(frame, CROP)
                if result is not None and len(result[0]) > 0:
                    crop = to_tensor(result[0][0]).unsqueeze(0).cuda()
                    fake = model.netG(crop * 2.0 - 1.0, latent_id)
                    if os.path.exists(frame_path):
                        os.remove(frame_path)
                    reverse2wholeimage([crop], [fake[0]], [result[1][0]], CROP,
                                       frame, logo, frame_path, not args.show_logo,
                                       pasring_model=parsing, use_mask=True, norm=model.spNorm)
                    swapped = cv2.imread(frame_path)
                    if swapped is None:
                        raise RuntimeError('Could not read the reconstructed frame.')
                    frame = swapped
                    detected += 1
                writer.write(frame)
                count += 1
                if count % 100 == 0:
                    print(f'Processed {count} frames; faces detected: {detected}', flush=True)
        if count == 0:
            raise ValueError('The input video contains no readable frames.')
        print(f'Saved {args.output}: {count} frames, {detected} faces swapped.')
        print('Note: the OpenCV output does not retain the original audio.')
    finally:
        cap.release()
        if writer is not None:
            writer.release()


if __name__ == '__main__':
    main()


