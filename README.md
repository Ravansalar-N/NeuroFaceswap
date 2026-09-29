This is the repository for deidentification by SimSwap preserving PD signs.

It needs python 3.10 and torch 2.10.
Other requirements are mentioned in environment.yml.

You should download the required checkpoints fron [here](https://drive.google.com/drive/folders/19OpSU9QNPCjZbzp1dJTaQEkdm4ubk9ye?usp=drive_link).

Copy `arcface_checkpoint.tar` into `./arcface_model`.

Copy `buffalo_l.zip` into `./insightface_func/models` and unzip it.

Copy `OpenGprahAU-ResNet50_second_stage.pth` and `resnet50-19c8e357.pth` into `./OpenGraphAU_ckp`.

Copy `79999_iter.pth` into `./parsing_model/checkpoint`.

Copy `people/` to `./checkpoints`.

If you want to extract the AU weights by XGBoost, you should run the following command on train and test videos:
```bash
python XGBoost.py \
    --out_dir your/output/directory \
    --train_root root/directory/to/your/train/videos \
    --test_root root/directory/to/your/test/videos \
    --extract_au_weights 
```
Note that train and test videos are stored in the form: `root/train/subjects/videos` and `root/test/subjects/videos`. 
Other arguments are in default mode.

Next step is to finetune the SimSwap model.
You should first convert your videos to images in folders. 
Each folder contains images of one subject. 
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
        --which_epoch 100
```
To analyze PD features of real videos you should run the following command:
