"""Plotting helpers."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches


def heatmap(matrix, rows, cols, title="", fmt=".2f", ax=None):
    ax = ax or plt.subplots(figsize=(1.1 * len(cols) + 2, 0.6 * len(rows) + 1.5))[1]
    m = np.asarray(matrix)
    ax.imshow(m, cmap="viridis")
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, format(m[i, j], fmt), ha="center", va="center",
                    color="white" if m[i, j] < m.mean() else "black", fontsize=8)
    ax.set_title(title)
    return ax


def show_boxes(image, boxes, ax=None, title=""):
    ax = ax or plt.subplots(figsize=(8, 6))[1]
    ax.imshow(image)
    for b in boxes:
        x1, y1, x2, y2 = b["bbox_2d"]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2, color="#ff4d4d"))
        ax.text(x1, y1 - 4, str(b.get("label", "")), color="white", fontsize=9,
                bbox={"facecolor": "#ff4d4d", "pad": 1, "lw": 0})
    ax.set_title(title)
    ax.axis("off")
    return ax
