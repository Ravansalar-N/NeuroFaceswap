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


def collect_id_experiment_data(base_dir, models, id_keys,
                            scalar_metrics=[], 
                            vec2sc_metrics=[], 
                            json_name = 'loss_log.json', 
                            num_seed=5, 
                            numAU=25
                            ):
    #models: map: key:value
    data = {k: {m: {i: [] for  i in id_keys} for m in models.values()} for k in scalar_metrics + vec2sc_metrics}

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
                    for i in id_keys:
                        for d in scalar_metrics:
                            data[d][key][i].append(row[f"loss_{i}_{d}_avg"])
                        for d in vec2sc_metrics:
                            data[d][key][i].append(np.mean(row[f"loss_{i}_{d}_avg"][:numAU]))
    return data


def plot_id(args):
    scalar_metrics = args.scalar_metrics
    vec2sc_metrics = args.vec2sc_metrics
    models = args.models
    num_charts = 0
    # scalar_metrics = ['id', 'au', 'feat', 'rec']
    # vec2sc_metrics = ['agr', 'pau']
    id_keys = [os.path.splitext(f)[0] for f in os.listdir(args.id_root) if f.lower().endswith((".png"))]

    data = collect_id_experiment_data(args.base_dir, models, id_keys, scalar_metrics, vec2sc_metrics, "loss_log_id.json", args.num_seed, args.numAU)
    data_m = {k: {m: [] for m in models.values()} for k in scalar_metrics + vec2sc_metrics}
    data_sd = {k: {m: [] for m in models.values()} for k in scalar_metrics + vec2sc_metrics}
    for key in models.values():
        for i in id_keys:
            for m in scalar_metrics+ vec2sc_metrics:
                data_m[m][key].append(np.mean(np.array(data[m][key][i])))
                data_sd[m][key].append(np.std(np.array(data[m][key][i])))

    # bar plots-------------------------------------------------------------------------
    for m in scalar_metrics + vec2sc_metrics:

        df = pd.DataFrame(data_m[m], index=id_keys)
        err = pd.DataFrame(data_sd[m], index=id_keys)
        if 'agr' in m:
            title = f'{m}_higher is better'
        else:
            title = f'{m}_lower is better'
        plot_bar(df, y_label=m, title=title, save_path=f"{args.out_dir}/{m}_bar_id_exp.png")
        num_charts += 1

    # comparison plots----------------------------------------------------------------------------
    '''vs_au = {k: {m: {i: () for i in id_keys} for m in models.values()} for k in args.comparison_metrics}

    for m in models.values():
        for d in args.comparison_metrics:
            for i, k in enumerate(id_keys):
                vs_au[d][m][k] = (data_m[d][m][i], data_sd[d][m][i], data_m['pau'][m][i], data_sd['pau'][m][i])

    n = len(id_keys)
    colors = [cm.tab20(i / n) for i in range(n)]
    markers = ['o', '*', '^']

    color_handles = [
        Line2D([0], [0], marker='o', linestyle='None',
            markerfacecolor=colors[i], markeredgecolor=colors[i],
            color='none', markersize=8, label=name)
        for i, name in enumerate(id_keys)
    ]


    for  d in args.comparison_metrics:
        fig, ax = plt.subplots(figsize=(9, 7))
        if d == 'id':
            desired_models = [ 'baseID',  'baseAU', 'pcgrad']
        elif d == 'rec':
            desired_models = [ 'baseREC', 'baseAU', 'pcgrad']
        elif d == 'feat':
            desired_models = [  'baseFEAT',  'baseAU', 'pcgrad']

            
        marker_handles = [
            Line2D([0], [0], marker=markers[j], linestyle='None',
                color='black', markerfacecolor='black',
                markeredgecolor='black', markersize=8, label=m)
            for j, m in enumerate(desired_models)
    ]
        for j, m in enumerate(desired_models):
            for i, (name, (d_m, d_sd, au_m, au_sd)) in enumerate(vs_au[d][m].items()):
                ax.errorbar(d_m, au_m, xerr=d_sd, yerr=au_sd, fmt=markers[j], 
                            capsize=5, label='_nolegend_', color=colors[i], markersize=8)
        
        legend1 = ax.legend(
        handles=color_handles,
        title='Identity',
        loc='upper left',
        bbox_to_anchor=(1.02, 1.00),
        frameon=True
        )

        ax.add_artist(legend1)
        ax.legend(
            handles=marker_handles,
            title='Model',
            loc='upper left',
            bbox_to_anchor=(1.15, 1.00),
            frameon=True
        )
        ax.set_xlabel(f'{d} Loss (Lower is better)')
        ax.set_ylabel('AU Loss (Lower is better)')
        ax.set_title(f'Trade-off: {d} vs. AU Preservation')
        ax.grid(True, linestyle='--', alpha=0.6)
        plt.savefig(f"{out_dir}/{d}-AU_id_exp.png", dpi=300, bbox_inches="tight")
        plt.close()

    '''
    print(f'{num_charts} id charts saved')