# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 09:19:10 2026

@author: vaish
HOMEWORK 1
"""

# Load libraries
import numpy as np
import pickle, os
import matplotlib
# Interactive backend enabled by default so pop-up figure windows display for students to observe figure size and tight layouts
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import scipy.stats as stats
import mne

os.makedirs("plots", exist_ok=True)

# Benedikt Ehinger's EEG Topographic Colormap (becp)
EHINGER_COLORS = [
    (0.2706, 0.4588, 0.7059),  # Deep Blue
    (0.5686, 0.7490, 0.8588),  # Soft Blue
    (0.8784, 0.9529, 0.9725),  # Ice Blue
    (1.0000, 1.0000, 0.7490),  # Neutral Yellow
    (0.9961, 0.8784, 0.5647),  # Warm Sand
    (0.9882, 0.5529, 0.3490),  # Coral Orange
    (0.8431, 0.1882, 0.1529)   # Deep Crimson
]
cmap_becp = LinearSegmentedColormap.from_list("becp", EHINGER_COLORS, N=256)

# Load neural dataset and metadata directly using relative path
data = np.load("day_1/data/neural_data.npy")
with open("day_1/data/metadata.pkl", "rb") as fh:
    meta = pickle.load(fh)

G, T, S, C, F = data.shape
gnames  = meta["group_names"]
fnames  = meta["feature_names"]
chnames = meta["channel_names"]
t_names = ["Baseline", "Task", "Rest"]

COLORS  = ["#2196F3", "#F44336", "#4CAF50"]   # blue · red · green
t_axis  = np.arange(T) 
RNG     = np.random.default_rng(2026)

# Style your plot theme
def setup_publication_style():
    """
    Applies clean, publication-quality defaults across Matplotlib figures.
    - Removes top/right clutter spines
    - Establishes crisp typography hierarchy
    - Ensures high-DPI vector rendering defaults
    """
    plt.rcParams.update({
        "font.family"          : "sans-serif",            # Primary font family category
        "font.sans-serif"     : ["Inter", "DejaVu Sans", "Helvetica", "Arial"],  # Preferred font fallback hierarchy
        "axes.spines.top"      : False,                  # Hide top spine boundary to reduce clutter
        "axes.spines.right"    : False,                  # Hide right spine boundary to reduce clutter
        "axes.linewidth"       : 1.5,                    # Line thickness for remaining left/bottom spines, changed from 1.2-1.5
        "axes.edgecolor"       : "#2E3654",              # Dark slate color for spine borders
        "axes.labelcolor"      : "#1E293B",              # High-contrast color for X/Y axis labels
        "axes.titlesize"       : 12,                     # Subplot title font size in points
        "axes.titleweight"     : "bold",                 # Bold font weight for subplot titles
        "axes.labelsize"       : 11,                     # Font size for X/Y axis labels
        "axes.labelweight"     : "medium",               # Medium font weight for axis labels
        "xtick.major.width"    : 1.2,                    # Line thickness of X-axis major tick marks
        "ytick.major.width"    : 1.2,                    # Line thickness of Y-axis major tick marks
        "xtick.labelsize"      : 9,                      # Font size for X-axis numeric tick labels
        "ytick.labelsize"      : 9,                      # Font size for Y-axis numeric tick labels
        "figure.titlesize"     : 14,                     # Main figure super-title font size
        "figure.titleweight"   : "bold",                 # Bold font weight for super-title
        "figure.dpi"           : 150,                    # Interactive display resolution (dots per inch)
        "savefig.dpi"          : 300,                    # High-resolution export DPI for publication
        "savefig.bbox"         : "tight",                # Automatically strip white padding around figure
    })

# Helper: mean ± SEM for one group's feature over time
def _mean_sem(g, fi):
    sig       = data[g, :, :, :, fi]          # (T, S, C)
    mu        = sig.mean(axis=(1, 2))          # (T,)  mean over S & C
    per_subj  = sig.mean(axis=2)              # (T, S) mean over C
    sem       = per_subj.std(axis=1) / np.sqrt(S)  # (T,)
    return mu, sem

print("Confidence bands  ->  plots/HW1_confidence_bars.png")

fig, ax = plt.subplots(figsize=(11, 4))
for g in range(G):
    mu, sem = _mean_sem(g, fi=2)   # alpha feature
    ax.plot(t_axis, mu, color=COLORS[g], lw=2, marker="o", markersize=6, label=gnames[g])
    ax.errorbar(t_axis, mu, yerr=sem, fmt='-o', capsize=6, capthick=1.8, label=gnames[g])
ax.set_xticks(t_axis)
ax.set_xticklabels(t_names, fontsize=10, fontweight="medium")
ax.set_xlabel("Timepoint", fontsize=11); ax.set_ylabel("Alpha Power ± SEM", fontsize=11)
ax.set_title("Mean Alpha Power with Standard Error Bars", fontsize=12)

# Position legend at the bottom below the plot frame so it never obscures confidence bands
ax.legend(loc="upper center",
          bbox_to_anchor=(0.5, -0.22), # Comment
          ncol=4, 
          frameon=False,
          fontsize=9)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("plots/HW1_confidence_bars.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)