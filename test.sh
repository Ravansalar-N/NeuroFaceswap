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

for i in 1 2 3 4 5; do
    python main.py \
        --phase test \
        --lambda_feat 2 \
        --lambda_id 10 \
        --lambda_rec 15 \
        --lambda_au_factor 0 \
        --pcgrad \
        --load_pretrain ./checkpoints/finetune/pcgrad_au0_s$i \
        --run_name pcgrad_au0_s$i \
        --out_root ./output/test_samples \
        --root_video ../UT_data/test \
        --pd_analysis_for_swap \
        --which_epoch 100

    for b in 0 0.25 0.5 0.75 1; do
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

        python main.py \
            --phase test \
            --lambda_feat 2 \
            --lambda_id 10 \
            --lambda_rec 15 \
            --lambda_au_factor 1 \
            --load_lambda_au \
            --pcgrad \
            --lambda_au_path ./output/xgboost/au_weights_w${b}.npy \
            --load_pretrain ./checkpoints/finetune/pcgrad_f1_w${b}_s$i \
            --run_name pcgrad_f1_w${b}_s$i \
            --out_root ./output/test_samples \
            --root_video ../UT_data/test \
            --pd_analysis_for_swap \
            --which_epoch 100

    done
done


python XGBoost.py \
    --models '{
        "pcgrad_au0_s":"pcb",
        "pcgrad_f1_w0_s":"pcfw0",
        "pcgrad_f1_w0.25_s":"pcfw0.25",
        "pcgrad_f1_w0.5_s":"pcfw0.5",
        "pcgrad_f1_w0.75_s":"pcfw0.75",
        "pcgrad_f1_w1_s":"pcfw1"
        }' \
    --out_dir output/xgboost/pcw_exp \
    --base_dir output/test_samples \
    --train_root ../UT_data/train \
    --test_root ../UT_data/test \
    --numAU 25 \
    --num_seed 5 \
    --analyze_models

#"f1_w1_s": "fw1", "f1_w0_s": "fw0", "aumix4d_f1_s": "f"
# --models '{"pcgrad_f1_w0_s":"pcfw0",
#         "pcgrad_f1_w_s":"pcfw",
#         "pcgrad_f1_w1_s":"pcfw1"}' \
#fw1 fw0 f
# plot different charts (images)
#au feat rec agr
# output/xgboost/au_weights_w0.25.npy output/xgboost/au_weights_w1.npy
python output/plots/plot_charts6.py \
    --models '{
        "pcgrad_au0_s":"pcb",
        "pcgrad_f1_w0_s":"pcfw0",
        "pcgrad_f1_w0.25_s":"pcfw0.25",
        "pcgrad_f1_w0.5_s":"pcfw0.5",
        "pcgrad_f1_w0.75_s":"pcfw0.75",
        "pcgrad_f1_w1_s":"pcfw1"
        }' \
    --base_model pcb\
    --non_base_models pcfw0 pcfw0.25 pcfw0.5 pcfw0.75 pcfw1 \
    --out_dir 'output/pcw_exp' \
    --base_dir "output/test_samples" \
    --id_root "./id_imgs" \
    --pd_results_path "output/xgboost/pcw_exp/xgboost_results.csv" \
    --pd_loss_path "output/xgboost/pcw_exp/PD_loss.csv" \
    --au_weights_paths output/xgboost/au_weights_w0.5.npy \
    --group_names w0.5 \
    --numAU 25 \
    --num_seed 5 \
    --scalar_metrics id feat rec \
    --vec_metrics pau agr \
    --vec2sc_metrics pau agr \
    --comparison_metrics id feat rec agr \
    --delta_metrics pau_vec \
    --load_au_weights \
    --frame \
    --comparison \
    --group \
    --bar \
    --pd \
    --delta_group
    # --delta_group

#plot video charts
# loss_45 pau_loss 
python output/plots/plot_charts6.py \
    --models '{
        "pcgrad_au0_s":"pcb",
        "pcgrad_f1_w0_s":"pcfw0",
        "pcgrad_f1_w0.25_s":"pcfw0.25",
        "pcgrad_f1_w0.5_s":"pcfw0.5",
        "pcgrad_f1_w0.75_s":"pcfw0.75",
        "pcgrad_f1_w1_s":"pcfw1"
        }' \
    --base_model pcb\
    --non_base_models pcfw0 pcfw0.25 pcfw0.5 pcfw0.75 pcfw1 \
    --out_dir 'output/pcw_exp' \
    --base_dir "output/test_samples" \
    --id_root "./id_imgs" \
    --pd_results_path "output/xgboost/pcw_exp/xgboost_results.csv" \
    --pd_loss_path "output/xgboost/pcw_exp/PD_loss.csv" \
    --au_weights_paths output/xgboost/au_weights_w0.5.npy \
    --group_names w0.5 \
    --numAU 25 \
    --num_seed 5 \
    --scalar_metrics corr_45 agr_45 loss_45 \
    --vec_metrics pau_loss corr agr pau_loss \
    --vec2sc_metrics pau_loss corr agr pau_loss \
    --comparison_metrics loss_45 corr_45 agr_45 corr agr \
    --delta_metrics pau_loss_vec \
    --load_au_weights \
    --video \
    --group \
    --bar \
    --delta_group


        # "pcgrad_f1_w0.25_s":"pcfw0.25",
        # "pcgrad_f1_w0.5_s":"pcfw0.5",
        # "pcgrad_f1_w0.75_s":"pcfw0.75",
        # pcfw0.25 pcfw0.5 pcfw0.75 
python statistical_tests.py \
    --models '{
        "pcgrad_au0_s":"pcb",
        "pcgrad_f1_w0_s":"pcfw0",
        "pcgrad_f1_w0.25_s":"pcfw0.25",
        "pcgrad_f1_w0.5_s":"pcfw0.5",
        "pcgrad_f1_w0.75_s":"pcfw0.75",
        "pcgrad_f1_w1_s":"pcfw1" 
        }' \
    --weight_map '{
        "pcfw0":"w0",
        "pcfw0.25":"w0.25",
        "pcfw0.5":"w0.5",
        "pcfw0.75":"w0.75",
        "pcfw1":"w1"
        }' \
    --base_model pcb\
    --non_base_models pcfw0 pcfw0.25 pcfw0.5 pcfw0.75 pcfw1 \
    --out_path 'output/pcw_exp/statistical_results.txt' \
    --base_dir "output/test_samples" \
    --weight_dir output/xgboost \
    --weights w0 w0.25 w0.5 w0.75 w1 \
    --numAU 25 \
    --num_seed 5 \
    --frame \
    --scalar_metrics id rec feat \
    --vec2sc_metrics per_au agr \
    --vec_metrics per_au agr


python statistical_tests.py \
    --models '{
        "pcgrad_au0_s":"pcb",
        "pcgrad_f1_w0_s":"pcfw0",
        "pcgrad_f1_w0.25_s":"pcfw0.25",
        "pcgrad_f1_w0.5_s":"pcfw0.5",
        "pcgrad_f1_w0.75_s":"pcfw0.75",
        "pcgrad_f1_w1_s":"pcfw1" 
        }' \
    --weight_map '{
        "pcfw0":"w0",
        "pcfw0.25":"w0.25",
        "pcfw0.5":"w0.5",
        "pcfw0.75":"w0.75",
        "pcfw1":"w1"
        }' \
    --base_model pcb\
    --non_base_models pcfw0 pcfw0.25 pcfw0.5 pcfw0.75 pcfw1 \
    --out_path 'output/pcw_exp/statistical_results_video.txt' \
    --base_dir "output/test_samples" \
    --weight_dir output/xgboost \
    --weights w0 w0.25 w0.5 w0.75 w1 \
    --numAU 25 \
    --num_seed 5 \
    --video \
    --scalar_metrics loss_45 agr_45 corr_45 \
    --vec2sc_metrics loss agr corr \
    --vec_metrics loss agr corr
# to see the training flow in mlflow run this:
# mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

