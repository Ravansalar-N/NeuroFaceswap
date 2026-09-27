import os
import json
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from plot_tools import  plot_bar, plot_comparison
import argparse
import json


def collect_video_experiment_data(base_dir, models, 
                            scalar_metrics=[], 
                            vec_metrics=[], 
                            vec2sc_metrics=[], 
                            json_name = 'video_log.json', 
                            num_seed=5, 
                            numAU=25
                            ):
    #models: map: key:value
    data_vec = {f'{k}_vec': {m: [] for m in models.values()} for k in  vec_metrics}
    data_sc = {k: {m: [] for m in models.values()} for k in scalar_metrics + vec2sc_metrics}
    data = {**data_sc, **data_vec}

    all_folders = os.listdir(base_dir)

    for s in range(1, num_seed + 1):
        for m, key in models.items():
            prefix = f"{m}{s}".lower()
            
            for folder in all_folders:
                if folder.lower().startswith(prefix):
                    json_path = os.path.join(base_dir, folder, json_name)
                    
                    with open(json_path, "r", encoding="utf-8") as f:
                        row = json.load(f)
                        row = row[-1] if isinstance(row, list) else row['total']
                    for d in scalar_metrics:
                        data[d][key].append(row[d])
                    for d in vec_metrics:
                        data[f'{d}_vec'][key].append(np.array(row[d][:numAU]))
                    for d in vec2sc_metrics:
                        data[d][key].append(np.mean(row[d][:numAU]))
    return data

def process_statistics(data, models, scalar_metrics, vec_metrics):
    """محاسبه میانگین و انحراف معیار"""
    data_m = {k: {m: [] for m in models} for k in scalar_metrics + vec_metrics}
    data_sd = {k: {m: [] for m in models} for k in scalar_metrics + vec_metrics}

    for key in models:
        # پردازش اسکیلرها
        for m in scalar_metrics:
            vals = np.array(data[m][key])
            data_m[m][key] = np.mean(vals)
            data_sd[m][key] = np.std(vals)

        # پردازش وکتورها
        for m in vec_metrics:
            stack = np.stack(data[m][key], axis=1)
            data_m[m][key] = np.mean(stack, axis=1)
            data_sd[m][key] = np.std(stack, axis=1)
            
    return data_m, data_sd

def create_delta_data(data, base_model, non_base_models, metrics):
    delta = {k: {m : [] for m in non_base_models} for k in metrics}
    for k in non_base_models:
        for m in metrics:
            delta[m][k] = data[m][k] - data[m][base_model]
    return delta

def create_groups(data, groups, models, metrics):
    group = {k: {m : [] for m in models} for k in metrics}
    for k in models:
        for m in metrics:
            for v in groups.values():
                group[m][k].append(np.mean(np.array(data[m][k][v])))
    return group
    
def plot_video(args):
    # scalar_metrics = ['loss_45', 'corr_45', 'agr_45']
    # vec_metrics = ['pau_loss', 'corr', 'agr']
    # vec2sc_metrics = ['pau_loss', 'corr', 'agr']
    num_charts = 0
    models = args.models
    data = collect_video_experiment_data(args.base_dir, models, 
                                        args.scalar_metrics, 
                                        args.vec_metrics, 
                                        args.vec2sc_metrics, 
                                        'video_log.json', 
                                        args.num_seed, 
                                        args.numAU
                                        )
    vec_metrics = [k for k in data.keys() if 'vec' in k]
    scalar_metrics = [k for k in data.keys() if 'vec' not in k]
    data_m, data_sd = process_statistics(data, models.values(), scalar_metrics, vec_metrics)

    # bar plots-------------------------------------------------------------------------
    for m in scalar_metrics:
        vec_m = []
        vec_sd = []
        for k in models.values():
            vec_m.append(data_m[m][k])
            vec_sd.append(data_sd[m][k])
        dic_m = {m: vec_m}
        dic_sd = {m: vec_sd}
        df = pd.DataFrame(dic_m, index=models.values())
        err = pd.DataFrame(dic_sd, index=models.values())
        if 'loss' in m:
            title = f'{m} ; Lower is better'
        else:
            title = f'{m} ; Higher is better'
        
        plot_bar(df, y_label=m, title=title, save_path=f"{args.out_dir}/{m}_bar_video.png", err=err)
        num_charts += 1
    
    # comparison plots----------------------------------------------------------------------------
    # desired_metrics = ['loss_45', 'corr_45', 'agr_45', 'corr', 'agr']

    vs_au = {k: {m: () for m in models.values()} for k in args.comparison_metrics}

    for m in models.values():
        for d in args.comparison_metrics:
            vs_au[d][m] = (data_m[d][m], data_sd[d][m], data_m['pau_loss'][m], data_sd['pau_loss'][m])

    n = len(models.values())
    colors = [cm.tab20(i / n) for i in range(n)]
    color_handles = [
        Line2D([0], [0], marker='o', linestyle='None',
            markerfacecolor=colors[i], markeredgecolor=colors[i],
            color='none', markersize=8, label=name)
        for i, name in enumerate(models.values())
    ]

    for  d in args.comparison_metrics:

        fig, ax = plt.subplots(figsize=(8, 6))

        for i, (name, (d_m, d_sd, au_m, au_sd)) in enumerate(vs_au[d].items()):
            ax.errorbar(d_m, au_m, xerr=d_sd, yerr=au_sd, fmt='o', 
                        capsize=5, label='_nolegend_', color=colors[i], markersize=8)
            # ax.annotate(name, (d_m, au_m), xytext=(5, 5), textcoords='offset points')

        legend1 = ax.legend(
        handles=color_handles,
        title='Models',
        loc='upper left',
        bbox_to_anchor=(1.02, 1.00),
        frameon=True
        )
        if d == 'loss_45':
            ax.set_xlabel(f'{d} (Lower is better)')
        else:
            ax.set_xlabel(f'{d} (Higher is better)')
        ax.set_ylabel('AU Loss (Lower is better)')
        ax.set_title(f'Trade-off: {d} vs. AU Preservation')
        ax.grid(True, linestyle='--', alpha=0.6)
        # ax.legend()
        plt.savefig(f"{args.out_dir}/{d}-AU_video.png", dpi=300, bbox_inches="tight")
        plt.close()
        num_charts += 1


    print(f'{num_charts} video charts saved')
        
def plot_delta_video(args):
    # delta vector & group plots--------------------------------------------------------------------
    num_charts = 0
    models = args.models
    data = collect_video_experiment_data(args.base_dir, models, 
                                        args.scalar_metrics, 
                                        args.vec_metrics, 
                                        args.vec2sc_metrics, 
                                        'video_log.json', 
                                        args.num_seed, 
                                        args.numAU
                                        )
    vec_metrics = [k for k in data.keys() if 'vec' in k]
    scalar_metrics = [k for k in data.keys() if 'vec' not in k]
    data_m, data_sd = process_statistics(data, models.values(), scalar_metrics, vec_metrics)

    delta = create_delta_data(data_m, args.base_model, args.non_base_models, args.delta_metrics)

    if args.load_au_weights:
        w = np.load(args.au_weights_path)

        groups = {'PD_related':   [idx for idx, val in enumerate(w) if 9 <= val <= 12],
                    'Swap_related': [idx for idx, val in enumerate(w) if 6 <= val <= 8],
                    'Non_critical': [idx for idx, val in enumerate(w) if 3 <= val <= 5]
                    }
    else:
        groups = args.groups

    delta_group = create_groups(delta, groups, args.non_base_models, args.delta_metrics)

    for m in args.delta_metrics:
        df = pd.DataFrame(delta_group[m], index=groups.keys())

        if 'loss' in m:
            title = f'delta_{m} group; lower is better'
        else:
            title = f'delta_{m} group loss; higher is better'

        plot_bar(df, y_label=f'delta_{m}_group', title=title, save_path=f"{args.out_dir}/{m}_delta_group_video.png")
        num_charts += 1

        df = pd.DataFrame(delta[m], index=args.aus)
        if 'loss' in m:
            title = f'delta_{m} vector; lower is better'
        else:
            title = f'delta_{m} vector loss; higher  is better'
        
        plot_bar(df, y_label=f'delta_{m}_vector', title=title, save_path=f"{args.out_dir}/{m}_delta_vector_video.png", x_label='AU number')
        num_charts += 1
    print(f'{num_charts} delta video plots saved')

    