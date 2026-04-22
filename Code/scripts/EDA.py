#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/21/26 at 13:04:51

@author: jalcibar
"""

import pandas as pd
import numpy as np
import scipy.io
import glob
import os
import matplotlib.pyplot as plt

# %% 1. Load dataset
path = "../data/external/Wenzhou Pack Degradation/wenzhou_dataset.csv"
df = pd.read_csv(path)

# %% 2. Plot capacity curves for all batteries
battery_label = {
    1:  "Cell_#01",
    2:  "Cell_#02",
    3:  "Cell_#03",
    4:  "Cell_#04",
    5:  "Cell_#05",
    6:  "Cell_#06",
    7:  "Cell_#07",
    9:  "Pack_#09",
    10: "Pack_#10",
    11: "Pack_#11",
    12: "Pack_#12",
    13: "Pack_#13",
}

cells = [1, 2, 3, 4, 5, 6, 7]
packs = [9, 10, 11, 12, 13]

capacity_per_cycle = (df.groupby(["battery_id", "cycle"])["capacity"].mean().reset_index())

# ? 2.1 plot Cells
fig1, ax1 = plt.subplots(figsize=(10, 6))
for battery_id, group in capacity_per_cycle.groupby("battery_id"):
    if battery_id in cells:
        ax1.plot(group["cycle"], group["capacity"], label=battery_label[battery_id], linewidth=1.5)
ax1.set_title("Cell Capacity Degradation Over Cycles", fontsize=13)
ax1.set_xlabel("Cycle", fontsize=11)
ax1.set_ylabel("Capacity", fontsize=11)
ax1.legend(title="Cells", loc="best")
# ax1.grid(True, alpha=0.3)
plt.tight_layout()
# fig1.savefig("capacity_cells.png", dpi=150)
plt.show()

# ? 2.2 plot Packs
fig2, ax2 = plt.subplots(figsize=(10, 6))
for battery_id, group in capacity_per_cycle.groupby("battery_id"):
    if battery_id in packs:
        ax2.plot(group["cycle"], group["capacity"], label=battery_label[battery_id], linewidth=1.5)
ax2.set_title("Pack Capacity Degradation Over Cycles", fontsize=13)
ax2.set_xlabel("Cycle", fontsize=11)
ax2.set_ylabel("Capacity", fontsize=11)
ax2.legend(title="Packs", loc="best")
# ax2.grid(True, alpha=0.3)
plt.tight_layout()
# fig2.savefig("capacity_packs.png", dpi=150)
plt.show()


# %%
import pandas as pd
import matplotlib.pyplot as plt

battery_label = {
    1:  "Cell_#01",
    2:  "Cell_#02",
    3:  "Cell_#03",
    4:  "Cell_#04",
    5:  "Cell_#05",
    6:  "Cell_#06",
    7:  "Cell_#07",
    9:  "Pack_#09",
    10: "Pack_#10",
    11: "Pack_#11",
    12: "Pack_#12",
    13: "Pack_#13",
}

cells = [1, 2, 3, 4, 5, 6, 7]
packs = [9, 10, 11, 12, 13]

markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p"]
capacity_per_cycle = (df.groupby(["battery_id", "cycle"])["capacity"].mean().reset_index())

def plot_group(battery_ids, title, filename):
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (battery_id, group) in enumerate(capacity_per_cycle.groupby("battery_id")):
        if battery_id not in battery_ids:
            continue
        every = max(1, len(group) // 20)  # show ~20 markers per line
        ax.plot(
            group["cycle"], group["capacity"],
            label=battery_label[battery_id],
            linewidth=1.5,
            # marker=markers[i % len(markers)],
            markevery=every,
            markersize=6,
        )
    ax.set_title(title, fontsize=22)
    ax.set_xlabel("Cycles", fontsize=20)
    ax.set_ylabel("Measured Capacity (Ah)", fontsize=20)
    ax.legend(loc="upper right", fontsize=16)
    # Increase the thickness of the axes
    ax = plt.gca()
    ax.spines['top'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['left'].set_linewidth(2)
    # Increase the thickness and size of tick marks and labels
    ax.tick_params(width=2, labelsize=18)
    # ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.show()


plot_group(cells, "Cell Capacity Degradation Over Cycles",  "capacity_cells.svg")
plot_group(packs, "Pack Capacity Degradation Over Cycles",  "capacity_packs.svg")

