set -e
# extract au weights based on their importance in xgboost
python pd_analysis.py \
    --root_video ../UT_data/train \
    --out_root ../UT_data/train \
    --run_name '' 


python pd_analysis.py \
    --root_video ../UT_data/test \
    --out_root ../UT_data/test \
    --run_name '' 

python pd_features_active.py \
    --npy_dir ../UT_data/test \
    --out_csv ../UT_data/test/real_act.csv

for i in 1 2 3 4 5; do 
    # python main.py \
    #     --phase train \
    #     --lambda_au_factor 1 \
    #     --lambda_vel_factor 3 \
    #     --lambda_corr_factor 0 \
    #     --niter 50 \
    #     --niter_decay 50 \
    #     --lr 0.00002 \
    #     --sample_freq 100 \
    #     --model_freq 100 \
    #     --eval_freq 1 \
    #     --log_frep 50 \
    #     --total_step 100 \
    #     --load_lambda_au \
    #     --lambda_au_path ./output/xgboost/au_weights_w1.npy \
    #     --run_name f1_v3_c0_d3_w1_s$i \
    #     --out_root ./output/test_samples

    python main.py \
        --phase test \
        --load_pretrain ./checkpoints/finetune/au0_w_s$i \
        --run_name au0_w_s$i \
        --out_root ./output/aus \
        --root_video ../UT_data/test \
        --pd_analysis_for_swap \
        --pd_analysis \
        --which_epoch 100
    
    python pd_features_active.py --npy_dir output/aus/au0_w_s$i \
        --out_csv output/aus/au0_w_s${i}/swap_act.csv \
        --mask_dir ../UT_data/test

done

python pd_cv.py --csv ../UT_data/train/train_act.csv ../UT_data/test/real_test_act.csv \
    --tasks E01,E02,E03,E04,E05,E06,E07,E08,E09,E10 \
    --family_sets 'var7;lvl;std;amp;vel;act;glob;all;task_only;meta' \
    --out_csv cv_scores_all.csv \
    --n_repeats 20 --n_perm 1000

python pd_cv.py --csv ../UT_data/train/train_act.csv ../UT_data/test/real_test_act.csv \
    --tasks E01,E02,E03,E04,E05,E06,E07,E08,E09,E10 \
    --family_sets 'avar7;alvl;astd;aamp;avel;aact;glob;all;task_only;meta' \
    --out_csv cv_scores_active.csv \
    --n_repeats 20 --n_perm 1000


python compare_swap.py \
    --train ../UT_data/train/train_act.csv \
    --real ../UT_data/test/real_test_act.csv \
    --swap output/aus/au0_w_s1/swap_feat_act.csv output/aus/au0_w_s2/swap_feat_act.csv output/aus/au0_w_s3/swap_feat_act.csv output/aus/au0_w_s4/swap_feat_act.csv output/aus/au0_w_s5/swap_feat_act.csv \
    --fams lvl,alvl,std,astd,amp,aamp,act,aact

# python neutral_vs_active.py --real ../UT_data/test --swap output/aus/au0_w_s1 --thr 0.003

python XGBoost_CV.py \
    --out_dir output/xgboost \
    --train_root ../UT_data/train \
    --test_root ../UT_data/test \
    --numAU 25 \
    --extract_au_weights \
    --beta 0 \
    --w_min 3 \
    --w_max 12 \
    --w_eye 0 \
    --w_name w1_e

# done
# to see the training flow in mlflow run this:
# mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
# extract aus


