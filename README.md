This is the repository for deidentification by SimSwap preserving PD signs.

## Requirements
It needs python 3.10 and torch 2.10.
Other requirements are mentioned in environment.yml.

You should download the required checkpoints fron [here](https://drive.google.com/drive/folders/19OpSU9QNPCjZbzp1dJTaQEkdm4ubk9ye?usp=drive_link).

Copy `arcface_checkpoint.tar` into `./arcface_model`.

Copy `buffalo_l.zip` into `./insightface_func/models` and unzip it.

Copy `OpenGprahAU-ResNet50_second_stage.pth` and `resnet50-19c8e357.pth` into `./OpenGraphAU_ckp`.

Copy `79999_iter.pth` into `./parsing_model/checkpoint`.

Copy `people/` to `./checkpoints`.

## Prepare data
Group video files by unique subjects, then split the subjects into `train` and `test` sets. To do this you can run `change_videos_to_images.py` by changing `SRC_DIR`, `TRAIN_DIR` and `TEST_DIR` to your desired directories. It identifies subjects by the first part of the video names. Now train and test videos are stored in the form: `root/train/<subject_id>/<video_file>` and `root/test/<subject_id>/<video_file>`. 

If you want to extract the AU weights by XGBoost, you should run the following command on train and test videos:
```bash
python XGBoost.py \
    --out_dir your/output/directory \
    --train_root root/directory/to/your/train/videos \
    --test_root root/directory/to/your/test/videos \
    --extract_au_weights \
    --w_name name/to/assign/to/au/weights
```
Other arguments are in default mode.

Next step is to finetune the SimSwap model.
You should first convert your videos to images in folders. 
Each folder contains images of all videos of one subject. Do it by running `change_videos_to_images.py`. 
Change the `SRC_DIR`, `TRAIN_DIR`, `TEST_DIR` and `N_TRAIN_PER_CLASS`. 

Then run the `preprocess_dataset.py` to crop the images (change the `SOURCE_ROOT` and `DEST_ROOT` according to your data).
Note that train and test data are now stored in the form: `root/train/subjects/images` and `root/test/subjects/images`. 

Then run the following command:

```bash
python main.py \
        --phase train \
        --dataset path/to/your/root/of/data \
        --expr_name finetune \
        --run_name name/of/this/run \
        --out_root path/to/the/root/folder/for/output \
        --lambda_au_path path/to/au/weights.npy \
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
Now checkpoints of the final model are saved to  `./checkpoints/expr_name/run_name`.
To test the model run the following:
```bash
python main.py \
        --phase test \
        --dataset path/to/your/root/of/data \
        --expr_name finetune \
        --run_name name/of/this/run \
        --out_root path/to/the/root/folder/for/output \
        --root_video path/to/folder/of/videos/for/video/evaluation \
        --openface_bin path/to/save/folder/of/openface \
        --load_lambda_au \
        --lambda_au_path path/to/au/weights.npy \
        --load_pretrain path/to/model/checkpoint \
        --which_epoch 100
```
To analyze PD features of swapped videos you should run the following command to extract and save pd features. Here `--root_video` must be the root folder of videos of test subjects, e.g `./root/test`.
```bash
python main.py \
        --phase test \
        --run_name name/of/this/run \
        --out_root path/to/the/root/folder/for/output \
        --root_video path/to/root/folder/of/videos \
        --load_lambda_au \
        --lambda_au_path path/to/au/weights.npy \
        --load_pretrain path/to/model/checkpoint \
        --pd_analysis \
        --pd_analysis_for_swap \
        --which_epoch 100
```
To extract PD features of real videos you should delete the `pd_analysis_for_swap` flag.

To train and test the XGBoost you should run:
```bash
python XGBoost.py \
    --models dictionary/of/desired/models/to/analyze \
    --out_dir directory/to/save/results \
    --base_dir directory/of/runs \
    --train_root root/directory/to/your/train/videos \
    --test_root root/directory/to/your/test/videos \
    --numAU 25 \
    --num_seed 5 \
    --analyze_models
```
Note that `models` should be a map of run folders to a name like: `'{"pcgrad_w1":"pcw1"}'`. 
Examples of all of these commands are shown in `test.sh` file.

Finally to plot the results you can run the following commands:
```bash
python output/plots/plot_charts6.py \
    --models dictionary/of/desired/models/to/plot \
    --base_model name/of/base/model \
    --non_base_models names/of/non/base/models \
    --out_dir output/directory \
    --base_dir directory/of/runs \
    --id_root "./id_imgs" \
    --pd_results_path path/to/xgboost_results.csv \
    --pd_loss_path path/to/PD_loss.csv \
    --au_weights_paths list/of/paths/of/au/weights \
    --group_names list/of/names/of/au/weights \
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
And for video plots run:
```bash
python output/plots/plot_charts6.py \
    --models dictionary/of/desired/models/to/plot \
    --base_model name/of/base/model \
    --non_base_models names/of/non/base/models \
    --out_dir output/directory \
    --base_dir directory/of/runs \
    --au_weights_paths list/of/paths/of/au/weights \
    --group_names list/of/names/of/au/weights \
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
To see the training progress by `mlflow` run:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

```
