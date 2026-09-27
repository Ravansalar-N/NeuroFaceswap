import os
import json
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.cm as cm
from matplotlib.lines import Line2D


def plot_bar(df, y_label, title, save_path, err=None, x_label=None):
    if err is not None:
        ax = df.plot(kind='bar',  yerr=err, figsize=(10, 6),  capsize=4)
        y_min = (df - err).min().min()
        y_max = (df + err).max().max()
    else:
        ax = df.plot(kind='bar', figsize=(10, 6),  capsize=4)
        y_min = df.min().min()
        y_max = df.max().max()

    margin = (y_max - y_min) * 0.1
    ax.set_ylim(bottom=y_min - margin, top=y_max + margin)

    plt.title(title)
    plt.ylabel(y_label)
    if x_label is not None:
        plt.xlabel(x_label)
    
    ax.tick_params(axis='x', labelrotation=0)

    plt.grid(axis='y', linestyle='--', alpha=0.7)

    ax.legend(bbox_to_anchor=(1.02, 1.0), loc='upper left', frameon=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_comparison(data_set, colors, color_handles, x_label, title, save_path, y_label='AU Loss (Lower is better)'):
    fig, ax = plt.subplots(figsize=(8, 6))

    for i, (name, (d_m, d_sd, au_m, au_sd)) in enumerate(data_set.items()):
        ax.errorbar(d_m, au_m, xerr=d_sd, yerr=au_sd, fmt='o', 
                    capsize=5, label='_nolegend_', color=colors[i], markersize=8)
        # اضافه کردن برچسب کنار نقطه
        # ax.annotate(name, (d_m, au_m), xytext=(5, 5), textcoords='offset points')

    legend1 = ax.legend(
    handles=color_handles,
    title='Models',
    loc='upper left',
    bbox_to_anchor=(1.02, 1.00),
    frameon=True
    )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, linestyle='--', alpha=0.6)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()