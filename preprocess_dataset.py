import os
import cv2
import glob
from tqdm import tqdm
import onnxruntime as ort

# Reduce ONNX Runtime logging (hide warnings)
ort.set_default_logger_severity(3)  # 0=VERBOSE, 1=INFO, 2=WARNING, 3=ERROR, 4=FATAL

from insightface_func.face_detect_crop_single import Face_detect_crop

# Main configuration
SOURCE_ROOT = "../UT_data_images/test"          # Root directory of the original dataset
DEST_ROOT = "../UT_data_images_cropped/test"   # Output directory for cropped/aligned faces
CROP_SIZE = 224

# Initialize InsightFace-based face cropper (loaded once)
app = Face_detect_crop(name="buffalo_l", root="./insightface_func/models")
app.prepare(ctx_id=0, det_thresh=0.6, det_size=(256, 256), mode="None")


def process_all():
    # Find all subfolders inside SOURCE_ROOT
    subfolders = [
        f for f in glob.glob(os.path.join(SOURCE_ROOT, "*"))
        if os.path.isdir(f)
    ]

    print(f"Number of subfolders found: {len(subfolders)}")

    for folder_path in subfolders:
        folder_name = os.path.basename(folder_path)
        print(f"Processing folder: {folder_name}")

        # Create the corresponding destination folder
        dest_folder = os.path.join(DEST_ROOT, folder_name)
        os.makedirs(dest_folder, exist_ok=True)

        # Find all .jpg images in this folder
        image_files = glob.glob(os.path.join(folder_path, "*.jpg"))

        # Process images with a progress bar
        for img_path in tqdm(image_files, desc=f"Processing {folder_name}"):
            img = cv2.imread(img_path)
            if img is None:
                continue

            # SimSwap-style face crop/alignment
            # Note: app.get returns a tuple: (list_of_cropped_faces, list_of_matrices)
            out = app.get(img, CROP_SIZE)

            if out is not None:
                cropped_faces, mats = out

                # Save the first detected face (same logic as your original code)
                filename = os.path.basename(img_path)
                save_path = os.path.join(dest_folder, filename)
                cv2.imwrite(save_path, cropped_faces[0])
            else:
                # If no face is detected, skip (or log it)
                print(f"Image skipped (no face detected): {img_path}")
                continue


if __name__ == "__main__":
    process_all()
    print("Processing completed successfully.")
