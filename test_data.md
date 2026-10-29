This is the guide to test if data has enouph PD signal or not.   
## Extract AUs
First extract aus for all train/test videos. they will be saved in `.npy` format with the same name of video.

```bash
python main.py \
    --phase test \
    --run_name '' \
    --out_root  path/to/(train/test)/videos/root \
    --root_video  path/to/(train/test)/videos/root \
    --pd_analysis
```

## Extract PD features from AUs
```bash
python pd_features_active.py \
    --npy_dir path/to/(train/test)/videos/root \
    --out_csv path/to/(train/test)/videos/root/real_act.csv
```

## Run PD classifier on PD features 
Features of all frames:
```bash
python pd_cv.py \
    --csv path/to/train/videos/root/real_act.csv [path/to/test/videos/root/real_act.csv] \
    --tasks emotion/action ids \
    --family_sets 'var7;lvl;std;amp;vel;act;glob;all;task_only;meta' \
    --out_csv path/to/output/scores.csv \
    --n_repeats 20 --n_perm 1000
```

Features of active frames:
```bash
python pd_cv.py \
    --csv path/to/train/videos/root/real_act.csv [path/to/test/videos/root/real_act.csv] \
    --tasks emotion/action ids \
    --family_sets 'avar7;alvl;astd;aamp;avel;aact;glob;all;task_only;meta' \
    --out_csv path/to/output/scores.csv \
    --n_repeats 20 --n_perm 1000
```
> **Note:** Train and test .csv paths can be can be written in following.
> **Note:** Tasks are the ids of emotions/actions of the videos in their names; eg: `E01,E02,E03`.

We can use the output of this part to show that the data have enough pd signal. 

Also, we can choose the family of significant features for loss functions or model analysis.

## Compare real and swap features
To see if PD features are saved or destroyed in swapping, first extract swap features:
```bash
python main.py \
    --phase test \
    --load_pretrain path/to/checkpoint/folder \
    --run_name name/of/output/folder/for/aus.npy \
    --out_root ./output/aus \
    --root_video path/to/test/videos/root \
    --pd_analysis_for_swap \
    --pd_analysis \
    --which_epoch 100
```
```bash   
python pd_features_active.py --npy_dir output/aus/<swap_run> \
    --out_csv swap_act1.csv \
    --mask_dir path/to/real/npy/test 
```

To compare real and swap features:
```bash
python compare_swap.py \
    --train path/to/train/videos/root/real_act.csv \
    --real path/to/test/videos/root/real_act.csv \
    --swap path/to/output/swap_act1.csv [path/to/output/swap_act2.csv ...] \
    --fams lvl,alvl,std,astd,amp,aamp,act,aact
```



