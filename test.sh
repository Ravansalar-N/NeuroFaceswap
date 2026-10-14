set -e
# extract au weights based on their importance in xgboost
# python pd_analysis.py \
#     --root_video ../UT_data/train \
#     --out_root ../UT_data/train \
#     --run_name '' 

# python pd_analysis.py \
#     --root_video ../UT_data/test \
#     --out_root ../UT_data/test \
#     --run_name '' 

# for b in 0 0.25 0.75 1; do
#     python XGBoost.py \
#         --out_dir output/xgboost \
#         --train_root ../UT_data/train \
#         --test_root ../UT_data/test \
#         --numAU 25 \
#         --num_seed 5 \
#         --extract_au_weights \
#         --beta $b \
#         --w_min 3 \
#         --w_max 12 \
#         --w_name w$b
# done

# train and test different models

# for i in 1; do
#     python main.py \
#         --phase test \
#         --load_pretrain ./checkpoints/finetune/auMix4d_f1_s$i-feat2-id10-rec15-G1 \
#         --run_name auMix4d_f1_s$i-feat2-id10-rec15-G1 \
#         --out_root ./output/test_samples \
#         --root_video ../UT_data/test \
#         --pd_analysis_for_swap \
#         --which_epoch 100

    # python main.py \
    #     --phase test \
    #     --load_pretrain ./checkpoints/finetune/au0_w_s$i \
    #     --run_name au0_w_s$i \
    #     --out_root ./output/test_samples \
    #     --root_video ../UT_data/test \
    #     --pd_analysis_for_swap \
    #     --which_epoch 100

    # python main.py \
    #     --phase test \
    #     --load_pretrain ./checkpoints/finetune/f1_w_s$i \
    #     --run_name f1_w_s$i \
    #     --out_root ./output/test_samples \
    #     --root_video ../UT_data/test \
    #     --pd_analysis_for_swap \
    #     --which_epoch 100

    # python main.py \
    #     --phase test \
    #     --load_pretrain ./checkpoints/finetune/f1_w0_s$i \
    #     --run_name f1_w0_s$i \
    #     --out_root ./output/test_samples \
    #     --root_video ../UT_data/test \
    #     --pd_analysis_for_swap \
    #     --which_epoch 100
    
    # python main.py \
    #     --phase test \
    #     --load_pretrain ./checkpoints/finetune/f1_w1_s$i \
    #     --run_name f1_w1_s$i \
    #     --out_root ./output/test_samples \
    #     --root_video ../UT_data/test \
    #     --pd_analysis_for_swap \
    #     --which_epoch 100

    
    # for b in 0 0.25 0.5 0.75 1; do
        # python main.py \
        #     --phase train \
        #     --lambda_feat 2 \
        #     --lambda_id 10 \
        #     --lambda_rec 15 \
        #     --lambda_au_factor 1 \
        #     --niter 50 \
        #     --niter_decay 50 \
        #     --lr 0.00002 \
        #     --sample_freq 100 \
        #     --model_freq 100 \
        #     --eval_freq 1 \
        #     --log_frep 20 \
        #     --total_step 100 \
        #     --load_lambda_au \
        #     --pcgrad \
        #     --lambda_au_path ./output/xgboost/au_weights_w$b.npy \
        #     --run_name pcgrad_f1_w${b}_s$i \
        #     --out_root ./output/test_samples \
        #     --times_G 1 \
        #     --resize_or_crop scale_width

#     python main.py \
#         --phase test \
#         --lambda_feat 2 \
#         --lambda_id 10 \
#         --lambda_rec 15 \
#         --lambda_au_factor 1 \
#         --load_lambda_au \
#         --pcgrad \
#         --lambda_au_path ./output/xgboost/au_weights_w.npy \
#         --load_pretrain ./checkpoints/finetune/pcgrad_f1_w_s$i \
#         --run_name pcgrad_f1_w_s$i \
#         --out_root ./output/test_samples \
#         --root_video ../UT_data/test \
#         --pd_analysis_for_swap \
#         --which_epoch 100

#     python main.py \
#         --phase test \
#         --lambda_feat 2 \
#         --lambda_id 10 \
#         --lambda_rec 15 \
#         --lambda_au_factor 1 \
#         --load_lambda_au \
#         --pcgrad \
#         --lambda_au_path ./output/xgboost/au_weights_old.npy \
#         --load_pretrain ./checkpoints/finetune/pcgrad_f1_s$i \
#         --run_name pcgrad_f1_s$i \
#         --out_root ./output/test_samples \
#         --root_video ../UT_data/test \
#         --pd_analysis_for_swap \
#         --which_epoch 100

#     # done
# done


# to see the training flow in mlflow run this:
# mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

python main.py \
    --phase train \
    --lambda_au_factor 1 \
    --lambda_vel_factor 3 \
    --lambda_corr_factor 3 \
    --niter 500 \
    --niter_decay 250 \
    --lr 0.00002 \
    --sample_freq 500 \
    --model_freq 200 \
    --eval_freq 1 \
    --log_frep 200 \
    --total_step 1000 \
    --load_lambda_au \
    --lambda_au_path ./output/xgboost/au_weights_w1.npy \
    --run_name f1_v3_c3_w1_s1 \
    --out_root ./output/test_samples \
    --times_G 1 \
    --resize_or_crop scale_width

python main.py \
    --phase test \
    --load_pretrain ./checkpoints/finetune/f1_v3_c3_w1_s1 \
    --run_name f1_v3_c3_w1_s1 \
    --out_root ./output/test_samples \
    --root_video ../UT_data/test \
    --pd_analysis_for_swap \
    --which_epoch 1000