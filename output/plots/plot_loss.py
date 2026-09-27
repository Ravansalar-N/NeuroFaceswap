import os
import json
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from plot_tools import plot_bar, plot_comparison

import json

def collect_experiment_data(base_dir, models, 
                            scalar_metrics=[], 
                            vec_metrics=[], 
                            vec2sc_metrics=[], 
                            json_name = 'loss_log.json', 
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
                        row = row[-1] if isinstance(row, list) else row

                    for d in scalar_metrics:
                        data[d][key].append(row[f"loss1_{d}_avg"])
                    for d in vec_metrics:
                        data[f'{d}_vec'][key].append(np.array(row[f"loss1_{d}_avg"][:numAU]))
                    for d in vec2sc_metrics:
                        data[d][key].append(np.mean(row[f"loss1_{d}_avg"][:numAU]))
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

def create_groups(data, groups, models, metrics):
    group = {k: {m : [] for m in models} for k in metrics}
    for k in models:
        for m in metrics:
            for v in groups.values():
                group[m][k].append(np.mean(np.array(data[m][k][v])))
    return group

def create_coparison_data(data_m, data_sd, models, metrics, num_color):
    data_set = {k: {m: () for m in models} for k in metrics}

    for m in models:
        for d in metrics:
            data_set[d][m] = (data_m[d][m], data_sd[d][m], data_m['pau'][m], data_sd['pau'][m])

    colors = [cm.tab20(i / num_color) for i in range(num_color)]
    color_handles = [
        Line2D([0], [0], marker='o', linestyle='None',
            markerfacecolor=colors[i], markeredgecolor=colors[i],
            color='none', markersize=8, label=name)
        for i, name in enumerate(models)
    ]
    return data_set, colors, color_handles

def create_delta_data(data, base_model, non_base_models, metrics):
    delta = {k: {m : [] for m in non_base_models} for k in metrics}
    for k in non_base_models:
        for m in metrics:
            delta[m][k] = data[m][k] - data[m][base_model]
    return delta



def plot_metrics(args):
    num_charts = 0
    models = args.models
    data = collect_experiment_data(args.base_dir, models, 
                                    args.scalar_metrics, 
                                    args.vec_metrics, 
                                    args.vec2sc_metrics, 
                                    'loss_log.json', 
                                    num_seed=args.num_seed, 
                                    numAU=args.numAU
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
        
        if 'agr' in m:
            title = f'{m}_higher is better'
        else:
            title = f'{m}_lower is better'

        plot_bar(df, y_label=m, title=title, save_path=f"{args.out_dir}/{m}_bar.png", err=err)
        num_charts += 1


    #agr_vec ----------------------------------------------------------------------------
    df = pd.DataFrame(data_m['agr_vec'], index=args.aus)
    plot_bar(df, y_label=f'agreement_vector', title=f'agreement vector; higher is better', 
            x_label='AU number', save_path=f"{args.out_dir}/agreement_vector.png")
    num_charts += 1

    # group----------------------------------------------------------------------------
    if args.load_au_weights:
        w = np.load(args.au_weights_path)

        groups = {'PD_related':   [idx for idx, val in enumerate(w) if 9 <= val <= 12],
                    'Swap_related': [idx for idx, val in enumerate(w) if 6 <= val <= 8],
                    'Non_critical': [idx for idx, val in enumerate(w) if 3 <= val <= 5]
                    }
    else:
        groups = args.groups
    
    data_group = create_groups(data_m, groups, models.values(), vec_metrics)

    for m in vec_metrics:
        # old weights
        df = pd.DataFrame(data_group[m], index=groups.keys())
        if 'agr' in m:
            title = f'{m} group; higher is better'
        else:
            title = f'{m} group loss; lower is better'

        plot_bar(df, y_label=f'{m} group', title=title, save_path=f"{args.out_dir}/{m}_group.png")
        num_charts += 1

    # comparison plots----------------------------------------------------------------------------

    n = len(models.values())
    vs_au, colors, color_handles = create_coparison_data(data_m, data_sd, models.values(), args.comparison_metrics, n)

    for  d in args.comparison_metrics:
        if 'agr' in d:
            x_label = 'AU agreement (Higher is better)'
        else:
            x_label = f'{d} Loss (Lower is better)'

        title = f'Trade-off: {d} vs. AU Preservation'
        plot_comparison(vs_au[d], colors, color_handles, x_label, title, save_path=f"{args.out_dir}/{d}-AU.png")
        num_charts += 1

    print(f'{num_charts} loss charts saved')
        
def plot_delta_static(args):
    num_charts = 0
    models = args.models
    data = collect_experiment_data(args.base_dir, models, 
                                    args.scalar_metrics, 
                                    args.vec_metrics, 
                                    args.vec2sc_metrics, 
                                    'loss_log.json', 
                                    num_seed=args.num_seed, 
                                    numAU=args.numAU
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
        if 'agr' in m:
            title = f'delta_{m} group; higher is better'
        else:
            title = f'delta_{m} group loss; lower is better'

        plot_bar(df, y_label=f'delta_{m}_group', title=title, save_path=f"{args.out_dir}/{m}_delta_group.png")
        num_charts += 1

        df = pd.DataFrame(delta[m], index=args.aus)
        if 'agr' in m:
            title = f'delta_{m} vector; higher is better'
        else:
            title = f'delta_{m} vector loss; lower is better'
        
        plot_bar(df, y_label=f'delta_{m}_vector', title=title, save_path=f"{args.out_dir}/{m}_delta_vector.png", x_label='AU number')
        num_charts += 1

    print(f'{num_charts} delta charts saved')
