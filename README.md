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
Group video files by unique subjects, then split the subjects into five folds by `fold_split.py`. 
Next, run `preprocess_dataset.py` to crop the images after setting `SOURCE_ROOT` and `DEST_ROOT` according to your video data root path. Note that the cropped images will now be stored in `root/<subject_id>/<images>`. 

For evaluation you should make k-frame clips from videos by the following:
```bash
python make_clips.py \
    --root_video video_data/root \
    --folds folds.csv \
    --k 100 \
    --out_root video_samples

```
Note that `folds.csv` is extracted from `subject_splits.json` created by `fold_split.py`.

## Finetune
Next, finetune the SimSwap model. 

### 1. Fine-tune SimSwap without AU loss (base)

```bash
for i in 1 2 3 4 5; do
    python main.py \
        --phase train \
        --dataset path/to/images/root \
        --expr_name finetune \
        --run_name base_fold$i \
        --out_root ./output/test_samples \
        --lambda_au_factor 0 \
        --lambda_vel_factor 0 \
        --lambda_corr_factor 0 \
        --eval_freq 1 \
        --fold $i \
        --lr 0.00002 \
        --model_freq 200 \
        --total_step 200
done
```
### 2. Fine-tune SimSwap with AU loss 
```bash
for i in 1 2 3 4 5; do
    python main.py \
        --phase train \
        --dataset path/to/images/root \
        --expr_name finetune \
        --run_name run_name_fold$i \
        --out_root ./output/test_samples \
        --lambda_au_factor 1 \
        --lambda_vel_factor 0 \
        --lambda_corr_factor 0 \
        --eval_freq 1 \
        --fold $i \
        --lr 0.00002 \
        --model_freq 200 \
        --total_step 200 \
        --load_lambda_au \
        --lambda_au_path output/xgboost/au_weights_<w_name>.npy
done
```
Model checkpoints will be saved to `./checkpoints/finetune/run_name`.

## Evaluation

To evaluate the fine-tuned model we first extract and save AUs and Ids from test clips then extract features from them:
```bash
for i in 1 2 3 4 5; do
    python main.py \
        --phase test \
        --expr_name finetune \
        --load_pretrain ./checkpoints/finetune/run_name_fold$i \
        --run_name run_name_fold$i \
        --out_root ./output/test_samples \
        --clip_dir video_samples/fold$i \
        --openface_bin path/to/openface/bin \
        --which_epoch 200
    
    python pd_features_active.py --npy_dir output/test_samples/run_name_fold$i \
        --out_csv output/test_samples/run_name_fold${i}/swap_features_act.csv \
        --mask_dir video_samples/fold$i
```
Evaluation outputs will be saved to `output/test_samples/<run_name>`.

## Comparison
To run leave-one-fold-out XGBoost on real clips, run:
```bash
    python XGBoost_folds.py \
    --clips path/to/5-fold/fold_features_act.csv \
    --folds folds.csv \
    --out_dir output/xgb_folds
```

To compare real and swap clips on each fold run:
```bash
for i in 1 2 3 4 5; do
  T=""
  for j in 1 2 3 4 5; do
    [ $j -ne $i ] && T="$T video_samples/fold${j}/fold_features_act.csv"
  done
  python compare_swap.py --train $T \
     --real video_samples/fold${i}/fold_features_act.csv \
     --swap output/test_samples/base_fold${i}/swap_features_act.csv \
     --fams lvl,alvl,std,astd,amp,aamp,act,aact \
     --dump dump_fold${i}.csv \
     --contrib contrib_fold${i}.csv
done
```
To aggregate results of folds run:
```bash
python aggregate_folds.py -i dump_fold1.csv dump_fold2.csv dump_fold3.csv dump_fold4.csv dump_fold5.csv -o aggregate_summary.csv
```
To see which feature degraded in base model, run `feature_degradation.py`. (Change it according to your need. It was made and ran by AI)

## Experiment Tracking (MLflow)
To inspect training progression, losses, and artifacts in the MLflow dashboard:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```
Navigate to http://localhost:5001 in your browser.

> **Note:** Example commands are in `test.sh` and `results.sh`.