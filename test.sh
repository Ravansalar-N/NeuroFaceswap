set -e
# extract au weights based on their importance in xgboost
python XGBoost.py \
    --out_dir output/xgboost \
    --train_root ../UT_data/train \
    --test_root ../UT_data/test \
    --numAU 25 \
    --num_seed 5 \
    --extract_au_weights \
    --beta 1 \
    --w_min 3 \
    --w_max 12

# train and test different models

# for i in 1 2 3 4 5; do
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
    #     --beta_xgb 1 \
    #     --lambda_au_path ./output/pd_plots/au_weights1_pc_s$i.npy \
    #     --run_name pcgrad_f1_w1_s$i \
    #     --times_G 1 \
    #     --resize_or_crop scale_width
    

    # python main.py \
    #     --phase test \
    #     --lambda_feat 2 \
    #     --lambda_id 10 \
    #     --lambda_rec 15 \
    #     --lambda_au_factor 1 \
    #     --load_lambda_au \
    #     --pcgrad \
    #     --beta_xgb 1 \
    #     --lambda_au_path ./output/pd_plots/au_weights1_pc_s$i.npy \
    #     --load_pretrain ./checkpoints/finetune/pcgrad_f1_w1_s$i \
    #     --run_name pcgrad_f1_w1_s$i \
    #     --which_epoch 100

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
    #     --beta_xgb 1 \
    #     --lambda_au_path ./output/pd_plots/au_weights1_s$i.npy \
    #     --run_name f1_w1_s$i \
    #     --times_G 1 \
    #     --resize_or_crop scale_width
    

    # python main.py \
    #     --phase test \
    #     --lambda_feat 2 \
    #     --lambda_id 10 \
    #     --lambda_rec 15 \
    #     --lambda_au_factor 1 \
    #     --load_lambda_au \
    #     --lambda_au_path ./output/pd_plots/au_weights1_s$i.npy \
    #     --load_pretrain ./checkpoints/finetune/f1_w1_s$i \
    #     --run_name f1_w1_s$i \
    #     --which_epoch 100

    # python main.py \
    #     --phase train \
    #     --lambda_feat 2 \
    #     --lambda_id 10 \
    #     --lambda_rec 15 \
    #     --niter 50 \
    #     --niter_decay 50 \
    #     --lr 0.00002 \
    #     --sample_freq 100 \
    #     --model_freq 100 \
    #     --eval_freq 1 \
    #     --log_frep 20 \
    #     --total_step 100 \
    #     --lambda_au_factor 1 \
    #     --load_lambda_au \
    #     --lambda_au_path ./output/pd_plots/au_weights0_pc_s$i.npy \
    #     --pcgrad \
    #     --beta_xgb 0 \
    #     --run_name pcgrad_f1_w0_s$i \
    #     --times_G 1 \
    #     --resize_or_crop scale_width
    

    # python main.py \
    #     --phase test \
    #     --lambda_feat 2 \
    #     --lambda_id 10 \
    #     --lambda_rec 15 \
    #     --lambda_au_factor 1 \
    #     --pcgrad \
    #     --beta_xgb 0 \
    #     --lambda_au_path ./output/pd_plots/au_weights0_pc_s$i.npy \
    #     --run_name pcgrad_f1_w0_s$i \
    #     --load_pretrain ./checkpoints/finetune/pcgrad_f1_w0_s$i \
    #     --which_epoch 100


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
    #     --lambda_au_indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 \
    #     --lambda_au_values 12 7 12 12 12 3 6 7 3 12 7 7 7 3 6 7 7 7 7 7 7 12 12 7 3 \
    #     --pcgrad \
    #     --run_name pcgrad_f1_s$i \
    #     --times_G 1 \
    #     --resize_or_crop scale_width
    

    # python main.py \
    #     --phase test \
    #     --lambda_feat 2 \
    #     --lambda_id 10 \
    #     --lambda_rec 15 \
    #     --lambda_au_factor 1 \
    #     --lambda_au_indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 \
    #     --lambda_au_values 12 7 12 12 12 3 6 7 3 12 7 7 7 3 6 7 7 7 7 7 7 12 12 7 3 \
    #     --pcgrad \
    #     --load_pretrain ./checkpoints/finetune/pcgrad_f1_s$i \
    #     --run_name pcgrad_f1_s$i \
    #     --which_epoch 100

    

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
    #     --run_name pcgrad_f1_w_s$i \
    #     --times_G 1 \
    #     --resize_or_crop scale_width
    

    # python main.py \
    #     --phase test \
    #     --lambda_feat 2 \
    #     --lambda_id 10 \
    #     --lambda_rec 15 \
    #     --lambda_au_factor 1 \
    #     --load_lambda_au \
    #     --pcgrad \
    #     --load_pretrain ./checkpoints/finetune/pcgrad_f1_w_s$i \
    #     --run_name pcgrad_f1_w_s$i \
    #     --which_epoch 100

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
    #     --beta_xgb 0 \
    #     --lambda_au_path ./output/pd_plots/au_weights0_s$i.npy \
    #     --run_name f1_w0_s$i \
    #     --times_G 1 \
    #     --resize_or_crop scale_width
    

#     python main.py \
#         --phase test \
#         --lambda_feat 2 \
#         --lambda_id 10 \
#         --lambda_rec 15 \
#         --lambda_au_factor 1 \
#         --load_lambda_au \
#         --beta_xgb 0 \
#         --lambda_au_path ./output/pd_plots/au_weights0_s$i.npy \
#         --load_pretrain ./checkpoints/finetune/f1_w0_s$i \
#         --run_name f1_w0_s$i \
#         --which_epoch 100
# done
# analyze pd metrics for swap models
python XGBoost.py \
    --models '{
        "pcgrad_au0_w_s":"pcbw",
        "pcgrad_f1_w_s":"pcfw",
        "pcgrad_f1_w1_s":"pcfw1",
        "pcgrad_f1_w0_s":"pcfw0",
        "pcgrad_au0_s":"pcb",
        "pcgrad_f1_s":"pcf",
        "au0_w_s":"bw",
        "f1_w_s":"fw",
        "f1_w1_s":"fw1",
        "f1_w0_s":"fw0",
        "au0_s":"b",
        "aumix4d_f1_s":"f"
        }' \
    --out_dir output/xgboost \
    --base_dir output/test_samples \
    --train_root ../UT_data/train \
    --test_root ../UT_data/test \
    --numAU 25 \
    --num_seed 5 \
    --analyze_models

# plot different charts (images)
python output/plots/plot_charts6.py \
    --models '{"au0_w_s": "bw", "f1_w_s": "fw", "f1_w1_s": "fw1", "f1_w0_s": "fw0", "aumix4d_f1_s": "f"}' \
    --base_model bw \
    --non_base_models fw fw1 fw0 f \
    --out_dir 'output/modular_plots' \
    --base_dir "output/test_samples" \
    --id_root "./id_imgs" \
    --pd_results_path "output/xgboost_results_pcgrad.csv" \
    --pd_loss_path "output/PD_loss_pcgrad.csv" \
    --au_weights_path "output/pd_plots/au_weights1_s5.npy" \
    --numAU 25 \
    --num_seed 5 \
    --scalar_metrics id au feat rec \
    --vec_metrics pau agr \
    --vec2sc_metrics agr pau \
    --comparison_metrics id feat rec agr \
    --delta_metrics pau_vec \
    --load_au_weights \
    --loss \
    --pd \
    --id \
    --delta_static

#plot video charts
python output/plots/plot_charts6.py \
    --models '{"au0_w_s": "bw", "f1_w_s": "fw", "f1_w1_s": "fw1", "f1_w0_s": "fw0", "aumix4d_f1_s": "f"}' \
    --base_model bw \
    --non_base_models fw fw1 fw0 f \
    --out_dir 'output/modular_plots' \
    --base_dir "output/test_samples" \
    --au_weights_path "output/pd_plots/au_weights1_s5.npy" \
    --numAU 25 \
    --num_seed 5 \
    --scalar_metrics loss_45 corr_45 agr_45 \
    --vec_metrics pau_loss corr agr \
    --vec2sc_metrics pau_loss corr agr \
    --comparison_metrics loss_45 corr_45 agr_45 corr agr \
    --delta_metrics pau_loss_vec \
    --load_au_weights \
    --video \
    --delta_video
