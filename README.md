This is the repository for deidentification by SimSwap preserving PD signs.

## Requirements
It needs python 3.10 and torch 2.10.
Other requirements are mentioned in environment.yml.

You should download the required checkpoints from [here](https://drive.google.com/drive/folders/19OpSU9QNPCjZbzp1dJTaQEkdm4ubk9ye?usp=drive_link).

Copy `arcface_checkpoint.tar` into `./arcface_model`.

Copy `buffalo_l.zip` into `./insightface_func/models` and unzip it.

Copy `OpenGprahAU-ResNet50_second_stage.pth` and `resnet50-19c8e357.pth` into `./OpenGraphAU_ckp`.

Copy `79999_iter.pth` into `./parsing_model/checkpoint`.

Copy `people/` to `./checkpoints`.

## Prepare data
Group video files by unique subjects, then split the subjects into train and test sets. To do this, run `change_videos_to_images.py` after updating `SRC_DIR`, `TRAIN_DIR`, and `TEST_DIR` to your desired paths and `N_TRAIN_PER_CLASS` to your desired number of train subjects per class. The script identifies subjects based on the prefix of the video filenames. As a result, train and test videos are organized as `root/train/<subject_id>/<video_files>` and `root/test/<subject_id>/<video_files>`. 

Next, run `preprocess_dataset.py` to crop the images after setting `SOURCE_ROOT` and `DEST_ROOT` according to your video data root path. Note that the cropped train and test images will now be stored in `root/train/<subject_id>/<images>` and `root/test/<subject_id>/<images>`. 

## Finetune
Next, finetune the SimSwap model. 

### 1. Extract AU Features
First, extract AU features for both the train and test splits of videos by running:
```bash
python main.py \
        --phase test \
        --run_name '' \
        --out_root  path/to/(train/test)/videos/root \
        --root_video  path/to/(train/test)/videos/root \
        --pd_analysis
```
This will save the extracted AU features as `test_features.csv` directly inside each respective video root directory.

### 2. Extract AU Weights
Then, train the XGBoost model to compute and extract the AU weights using:
```bash
python XGBoost.py \
    --out_dir output/xgboost \
    --train_root path/to/train/test_features.csv \
    --test_root path/to/test/test_features.csv \
    --extract_au_weights \
    --w_name <weights_tag> \
    --beta <shap_weight> \
    --w_min 3 \
    --w_max 12
```
Once completed, the computed AU weights will be saved to `output/xgboost/au_weights_<w_name>.npy`.

### 3. Fine-tune SimSwap
Next, fine-tune the SimSwap model by running:
```bash
python main.py \
        --phase train \
        --dataset path/to/train/images/root \
        --expr_name finetune \
        --run_name <run_name> \
        --lambda_au_path output/xgboost/au_weights_<w_name>.npy \
        --lambda_feat 2 \
        --lambda_id 10 \
        --lambda_rec 15 \
        --lambda_au_factor 1 \
        --niter 50 \
        --niter_decay 50 \
        --lr 0.00002 \
        --model_freq 100 \
        --total_step 100 \
        --load_lambda_au \
        --pcgrad \
        --resize_or_crop scale_width
```
> **Note:** To disable PCGrad, simply omit the `--pcgrad` flag.

Model checkpoints will be saved to `./checkpoints/finetune/<run_name>`.

## Evaluation
### 1. Test Loss & Swap Metrics
To evaluate the fine-tuned model on test samples, run:
```bash
python main.py \
        --phase test \
        --dataset path/to/train/images/root \
        --expr_name finetune \
        --run_name <run_name> \
        --out_root output/test_samples \
        --root_video path/to/test/videos/root \
        --openface_bin path/to/openface/bin \
        --load_pretrain ./checkpoints/finetune/<run_name> \
        --pd_analysis_for_swap \
        --which_epoch 100
```
Evaluation outputs will be saved to `output/test_samples/<run_name>`.

### 2. PD metrics
Evaluate Parkinson’s Disease (PD) classification metrics by running XGBoost on the swapped video features:
```bash
python XGBoost.py \
    --models '{"<run_name>": "<model_alias>"}' \
    --out_dir output/xgboost/results \
    --base_dir ./output/test_samples \
    --train_root path/to/train/test_features.csv \
    --test_root path/to/test/test_features.csv \
    --numAU 25 \
    --num_seed 5 \
    --analyze_models
```
> **Note:** `--models` accepts a JSON mapping of run names to model aliases (e.g., `'{"pcgrad_w1": "pcw1"}'`).

Results will be written to `output/xgboost/results`. Refer to `test.sh` for complete execution examples.

## Plot
### Frame-Level Plots
To visualize frame-level evaluation metrics:
```bash
python output/plots/plot_charts6.py \
    --models '{"<run_name>": "<model_alias>"}' \
    --base_model <base_alias> \
    --non_base_models <non_base_alias_1> <non_base_alias_2> \
    --out_dir output/results \
    --base_dir output/test_samples \
    --id_root "./id_imgs" \
    --pd_results_path output/xgboost/results/xgboost_results.csv \
    --pd_loss_path output/xgboost/results/PD_loss.csv \
    --au_weights_paths <path/to/au_weights_w_name1.npy> <path/to/au_weights_w_name2.npy> \
    --group_names <w_name1> <w_name2> \
    --numAU 25 \
    --num_seed 5 \
    --scalar_metrics id au feat rec \
    --vec_metrics pau agr \
    --vec2sc_metrics agr pau \
    --comparison_metrics id feat rec agr \
    --delta_metrics pau_vec \
    --load_au_weights \
    --frame \
    --group \
    --bar \
    --comparison \
    --pd \
    --id \
    --delta \
    --delta_group
```
### Video-Level Plots
To generate video-level metric plots:
```bash
python output/plots/plot_charts6.py \
    --models '{"<run_name>": "<model_alias>"}' \
    --base_model <base_alias> \
    --non_base_models <non_base_alias_1> <non_base_alias_2> \
    --out_dir output/results \
    --base_dir output/test_samples \
    --au_weights_paths <path/to/au_weights_w_name1.npy> <path/to/au_weights_w_name2.npy> \
    --group_names <w_name1> <w_name2> \
    --numAU 25 \
    --num_seed 5 \
    --scalar_metrics loss_45 corr_45 agr_45 \
    --vec_metrics pau_loss corr agr \
    --vec2sc_metrics pau_loss corr agr \
    --comparison_metrics loss_45 corr_45 agr_45 corr agr \
    --delta_metrics pau_loss_vec \
    --load_au_weights \
    --video \
    --group \
    --bar \
    --comparison \
    --delta \
    --delta_group
```

## Statistical analysis
Statistical testing (e.g., Paired Wilcoxon Signed-Rank test, effect size 𝑟, and post-hoc power analysis) can be computed for both frame- and video-level metrics:

### Frame-Level Analysis
```bash
python statistical_tests.py \
    --models '{"<run_name>": "<model_alias>"}' \
    --weight_map '{"<model_alias>": "<w_name>"}' \
    --base_model <base_alias> \
    --non_base_models <non_base_alias_1> <non_base_alias_2> \
    --out_path output/results/statistical_results_frame.txt \
    --base_dir ./output/test_samples \
    --weight_dir output/xgboost \
    --weights <w_name1> <w_name2> \
    --numAU 25 \
    --num_seed 5 \
    --frame \
    --scalar_metrics id rec feat \
    --vec2sc_metrics per_au agr \
    --vec_metrics per_au agr
```
### Video-Level Analysis
```bash
python statistical_tests.py \
    --models '{"<run_name>": "<model_alias>"}' \
    --weight_map '{"<model_alias>": "<w_name>"}' \
    --base_model <base_alias> \
    --non_base_models <non_base_alias_1> <non_base_alias_2> \
    --out_path output/results/statistical_results_video.txt \
    --base_dir ./output/test_samples \
    --weight_dir output/xgboost \
    --weights <w_name1> <w_name2> \
    --numAU 25 \
    --num_seed 5 \
    --video \
    --scalar_metrics loss_45 agr_45 corr_45 \
    --vec2sc_metrics loss agr corr \
    --vec_metrics loss agr corr
```

## Experiment Tracking (MLflow)
To inspect training progression, losses, and artifacts in the MLflow dashboard:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```
Navigate to http://localhost:5001 in your browser.

> **Note:** Example commands are in `test.sh` and `results.sh`.