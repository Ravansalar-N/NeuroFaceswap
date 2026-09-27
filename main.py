from finetune import Train
from evaluation import Eval, Eval_ID
from XGBoost import train as xgb_train
from XGBoost import test as xgb_test
from XGBoost import extract_au_weights
# from video_analysis_cache import extract_AU_features, Eval_video
from options.train_options import TrainOptions

from video_evaluation import Eval_video

from video_analysis import extract_AU_features



if __name__ == '__main__':
    opt         = TrainOptions().parse()
    if opt.phase == 'train':
        if opt.load_lambda_au:
            model_xgb, x_tr = xgb_train()
            _, _, x_te = xgb_test(model_xgb, root_dir='../UT_data/test')
            extract_au_weights(model_xgb, x_tr, x_te, beta = opt.beta_xgb, out_path=opt.lambda_au_path)
        Train(opt)
    elif opt.phase == 'test':
        Eval(opt)
        Eval_ID(opt)
        Eval_video(opt)
        extract_AU_features(opt)