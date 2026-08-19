# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 12:12:47 2026

@author: vaish
HW 4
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



print("Correlation matrix -> plots/HW_correlation_matrix.png")

# Initialize a 3x3 grid with synchronized axes
fig, axes = plt.subplots(3, 3, figsize=(14, 12), sharex=True, sharey=True)


for t, t_label in enumerate(t_names):
    # Inner loop: Cohorts (Columns 0, 1, 2)
    for g, g_label in enumerate(gnames):
        
        ax = axes[t, g]
        mat = data[g, t].reshape(-1, F)
        corr = np.corrcoef(mat.T)
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        
        for i in range(F):
            for j in range(F):
                r = corr[i, j]
                col = "w" if abs(r) > 0.60 else "k"
                ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=7, color=col)
        
        if t == 0:
            ax.set_title(g_label, fontsize=11, fontweight="bold", pad=8)
            
        if g == 0:
            ax.set_ylabel(f"{t_label}\n", fontsize=11, fontweight="bold")
            ax.set_yticks(range(F))
            ax.set_yticklabels(fnames, fontsize=8)
            
        if t == 2:
            ax.set_xticks(range(F))
            ax.set_xticklabels(fnames, rotation=45, ha="right", fontsize=8)


fig.subplots_adjust(right=0.88, top=0.92, bottom=0.08, hspace=0.15, wspace=0.15)
cbar_ax = fig.add_axes([0.91, 0.25, 0.02, 0.5])
fig.colorbar(im, cax=cbar_ax, label="Pearson $r$")

fig.suptitle("Feature Correlation Dynamics (Timepoint × Cohort)", fontsize=14, fontweight="bold")
fig.savefig("plots/HW_correlation_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close(fig)