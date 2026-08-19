# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 11:42:27 2026

@author: vaish
HW 3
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

# Construct MNE Info object with standard 10-20 montage
info = mne.create_info(ch_names=chnames, sfreq=125, ch_types="eeg")
montage = mne.channels.make_standard_montage("standard_1020")
info.set_montage(montage)

group_alpha_powers = np.array([data[g, :, :, :, 2].mean(axis=(0, 1)) for g in range(G)])

# Global vmin and vmax across ALL groups
global_vmin = group_alpha_powers.min()
global_vmax = group_alpha_powers.max()

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for g in range(G):
    # Mean alpha power per channel across time and subjects
    alpha_power = data[g, :, :, :, 2].mean(axis=(0, 1))   # shape (32,)
    
    vlim=(global_vmin,global_vmax)
    im, _ = mne.viz.plot_topomap(
        alpha_power, info, axes=axes[g], show=False, cmap=cmap_becp, vlim=(global_vmin, global_vmax))
    
    axes[g].set_title(f"{gnames[g]} — Alpha Topography", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=axes[g], shrink=0.75, pad=0.04)

fig.suptitle("MNE Scalp Topography: Alpha Power Across Cohorts", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig("plots/HW3_mne_topoplot.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)