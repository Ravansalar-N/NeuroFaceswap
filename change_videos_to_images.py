import os
import random
import cv2
from tqdm import tqdm

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
SRC_DIR = "../UT_data_test_videos"                 # Source directory containing videos
TRAIN_DIR = "../UT_data_test_videos/train"         # Output directory for training images
TEST_DIR = "../UT_data_test_videos/test"           # Output directory for testing images

SEED = 42
N_TRAIN_PER_CLASS = 3                 # Number of PD and HC subjects in training

# Supported video extensions
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Output image settings
IMAGE_EXT = ".jpg"
JPEG_QUALITY = 95
# ------------------------------------------------------------------


def get_subject_id(filename):
    """
    Extract the subject ID from a filename: 'HC-S01-E01.mp4' -> 'HC-S01'
    """
    stem = os.path.splitext(filename)[0]
    parts = stem.split("-")
    if len(parts) < 2:
        raise ValueError(f"Cannot extract subject ID from filename: {filename}")
    return "-".join(parts[:2])


def collect_video_files(src_path):
    """Collect video files and group them by subject ID."""
    if not os.path.isdir(src_path):
        raise FileNotFoundError(f"Source directory does not exist: {src_path}")

    subject_map = {}
    for filename in sorted(os.listdir(src_path)):
        full_path = os.path.join(src_path, filename)
        if not os.path.isfile(full_path):
            continue

        extension = os.path.splitext(filename)[1].lower()
        if extension not in VIDEO_EXTS:
            continue

        subject_id = get_subject_id(filename)
        subject_map.setdefault(subject_id, []).append(full_path)
    return subject_map


def split_subjects(subject_map):
    """Stratified split for PD and HC subjects."""
    pd_subjects = sorted([s for s in subject_map if s.startswith("PD")])
    hc_subjects = sorted([s for s in subject_map if s.startswith("HC")])

    if len(pd_subjects) < N_TRAIN_PER_CLASS or len(hc_subjects) < N_TRAIN_PER_CLASS:
        raise ValueError("Insufficient subjects for the requested split.")

    rng = random.Random(SEED)
    train_subjects = set(rng.sample(pd_subjects, N_TRAIN_PER_CLASS) + 
                         rng.sample(hc_subjects, N_TRAIN_PER_CLASS))
    test_subjects = set(subject_map) - train_subjects

    return sorted(train_subjects), sorted(test_subjects)


def extract_video_frames(video_path, output_dir, video_prefix):
    """
    Extract frames and save them directly in output_dir 
    with the video name as a prefix.
    """
    os.makedirs(output_dir, exist_ok=True)
    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        print(f"Warning: Could not open video: {video_path}")
        return 0, 0

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_index = 0
    saved_count = 0

    with tqdm(total=total_frames if total_frames > 0 else None,
              desc=f"Processing {video_prefix}", unit="frame", leave=False) as pbar:
        while True:
            success, frame = capture.read()
            if not success:
                break

            frame_index += 1
            pbar.update(1)
            if frame is None:
                continue

            # Format: video_name_frame_000001.jpg
            image_name = f"{video_prefix}_frame_{frame_index:06d}{IMAGE_EXT}"
            image_path = os.path.join(output_dir, image_name)

            saved = cv2.imwrite(image_path, frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if saved:
                saved_count += 1

    capture.release()
    return frame_index, saved_count


def process_dataset():
    subject_map = collect_video_files(SRC_DIR)
    if not subject_map:
        print("No videos found.")
        return

    train_subs, test_subs = split_subjects(subject_map)
    train_set, test_set = set(train_subs), set(test_subs)

    print(f"Split: Train={len(train_subs)}, Test={len(test_subs)}")

    total_saved = 0
    for subject_id, video_paths in sorted(subject_map.items()):
        target_root = TRAIN_DIR if subject_id in train_set else TEST_DIR
        subject_output_dir = os.path.join(target_root, subject_id)
        
        print(f"\nSubject: {subject_id}")
        for video_path in sorted(video_paths):
            video_stem = os.path.splitext(os.path.basename(video_path))[0]
            
            _, saved = extract_video_frames(
                video_path, 
                subject_output_dir, 
                video_stem
            )
            total_saved += saved

    print(f"\nDone. Total images saved: {total_saved}")


if __name__ == "__main__":
    process_dataset()
