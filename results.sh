set -e

# MODELS='{
#     "pcgrad_au0_s": "pcb",
#     "pcgrad_f1_w0_s": "pcfw0",
#     "pcgrad_f1_w0.25_s": "pcfw0.25",
#     "pcgrad_f1_w0.5_s": "pcfw0.5",
#     "pcgrad_f1_w0.75_s": "pcfw0.75",
#     "pcgrad_f1_w1_s": "pcfw1",
#     "pcgrad_f1_w_s":"pcfw0.65",
#     "pcgrad_f1_s":"pcf"
#     }'
# BASE_MODEL="pcb"
# NON_BASE_MODELS="pcfw0 pcfw0.25 pcfw0.5 pcfw0.75 pcfw1 pcfw0.65 pcf"


# WEIGHTS_MAP='{
#     "pcfw0":"w0",
#     "pcfw0.25":"w0.25",
#     "pcfw0.5":"w0.5",
#     "pcfw0.75":"w0.75",
#     "pcfw1":"w1",
#     "pcfw0.65":"w",
#     "pcf":"old"
#     }'
# WEIGHTS="w0 w0.25 w0.5 w0.75 w1 w old"
# EXPR_NAME="pc_stat"


MODELS='{
    "au0_w_s": "b",
    "f1_w0_s": "fw0",
    "f1_w1_s": "fw1",
    "f1_w_s":"fw0.65",
    "auMix4d_f1_s":"f",
    "f1_v3_c3_w1_s":"fv3c3d1w1",
    "f1_v3_c3_d3_w1_s":"fv3c3d3w1",
    "f1_v3_c0_d3_w1_s":"fv3c0d3w1"
}'

BASE_MODEL="b"
NON_BASE_MODELS="fw0 fw1 fw0.65 f fv3c3d1w1 fv3c3d3w1 fv3c0d3w1"


WEIGHTS_MAP='{
    "fw0":"w0",
    "fw1":"w1",
    "fw0.65":"w",
    "f":"old",
    "fv3c3d1w1":"w1",
    "fv3c3d3w1":"w1",
    "fv3c0d3w1":"w1"
    }'
WEIGHTS="w0 w1 w old we"
EXPR_NAME="stat_tests"

# python XGBoost.py \
#     --models "$MODELS" \
#     --out_dir output/xgboost/$EXPR_NAME \
#     --base_dir output/test_samples \
#     --train_root ../UT_data/train \
#     --test_root ../UT_data/test \
#     --numAU 25 --num_seed 5 --analyze_models


# plot different charts (images)
#au feat rec agr vel corr
# output/xgboost/au_weights_w0.25.npy output/xgboost/au_weights_w1.npy
# python output/plots/plot_charts6.py \
#     --models "$MODELS" \
#     --base_model "$BASE_MODEL" \
#     --non_base_models $NON_BASE_MODELS \
#     --out_dir output/$EXPR_NAME \
#     --base_dir "output/test_samples" \
#     --id_root "./id_imgs" \
#     --pd_results_path "output/xgboost/$EXPR_NAME/xgboost_results.csv" \
#     --pd_loss_path "output/xgboost/$EXPR_NAME/PD_loss.csv" \
#     --au_weights_paths output/xgboost/au_weights_w1.npy \
#     --group_names w1 \
#     --numAU 25 --num_seed 5 \
#     --scalar_metrics id feat rec \
#     --vec_metrics pau agr \
#     --vec2sc_metrics pau agr \
#     --comparison_metrics id feat rec agr \
#     --delta_metrics pau_vec \
#     --load_au_weights \
#     --frame --comparison --group --bar --pd --delta_group --delta_group

#plot video charts
# loss_45 pau_loss 
# python output/plots/plot_charts6.py \
#     --models "$MODELS" \
#     --base_model "$BASE_MODEL" \
#     --non_base_models $NON_BASE_MODELS \
#     --out_dir output/$EXPR_NAME \
#     --base_dir "output/test_samples" \
#     --id_root "./id_imgs" \
#     --pd_results_path "output/xgboost/$EXPR_NAME/xgboost_results.csv" \
#     --pd_loss_path "output/xgboost/$EXPR_NAME/PD_loss.csv" \
#     --au_weights_paths output/xgboost/au_weights_w1.npy \
#     --group_names w1 \
#     --numAU 25 \
#     --num_seed 5 \
#     --scalar_metrics corr_45 agr_45 loss_45 \
#     --vec_metrics pau_loss corr agr pau_loss \
#     --vec2sc_metrics pau_loss corr agr pau_loss \
#     --comparison_metrics loss_45 corr_45 agr_45 corr agr \
#     --delta_metrics pau_loss_vec \
#     --load_au_weights \
#     --video \
#     --group \
#     --bar \
#     --delta_group


python stat_tests.py \
    --models "$MODELS" \
    --weight_map "$WEIGHTS_MAP" \
    --base_model "$BASE_MODEL" \
    --non_base_models $NON_BASE_MODELS  \
    --out_path output/$EXPR_NAME/statistical_results.txt \
    --base_dir "output/test_samples" \
    --weight_dir output/xgboost \
    --weights $WEIGHTS \
    --numAU 25 --num_seed 1


# python statistical_tests.py \
#     --models "$MODELS" \
#     --weight_map "$WEIGHTS_MAP" \
#     --base_model "$BASE_MODEL" \
#     --non_base_models $NON_BASE_MODELS \
#     --out_path output/$EXPR_NAME/statistical_results_video.txt \
#     --base_dir "output/test_samples" \
#     --weight_dir output/xgboost \
#     --weights $WEIGHTS \
#     --numAU 25 --num_seed 5 --video \
#     --scalar_metrics loss_45 agr_45 corr_45 \
#     --vec2sc_metrics loss agr corr \
#     --vec_metrics loss agr corr

# python statistical_tests.py \
#     --models "$MODELS" \
#     --weight_map "$WEIGHTS_MAP" \
#     --base_model "$BASE_MODEL" \
#     --non_base_models $NON_BASE_MODELS \
#     --out_path output/$EXPR_NAME/statistical_results_pd.txt \
#     --pd_loss_path "output/xgboost/$EXPR_NAME/PD_loss_subjects.csv" \
#     --weight_dir output/xgboost \
#     --weights $WEIGHTS --pd