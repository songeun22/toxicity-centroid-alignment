"""One purple ramp for every figure.

Bars, lines, and heatmaps all use this ramp. Text is black.
Each axes is a closed rectangle. Large tick numbers are written as
a small mantissa with a shared ×10^n offset.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from cycler import cycler

from data.identities import GROUP_COLUMNS

# Light to dark, sampled from a single violet. The darkest step matches
# the emphasized bar in a monochrome paper figure; the light end stays
# visible on white.
RAMP = [
    "#E6DDF6",
    "#CDBBEA",
    "#B094DC",
    "#8F6DCE",
    "#6E49BE",
    "#4E2E9E",
    "#311C78",
]

# Heatmap stops stay in the same violet, but the dark end is the mid ramp
# so black cell labels stay readable. Bars use the full ramp; their labels
# sit outside the fill.
CMAP_SEQUENTIAL = LinearSegmentedColormap.from_list(
    "violet",
    ["#F7F4FC", "#E6DDF6", "#CDBBEA", "#B094DC", "#8F6DCE"],
)
CMAP_DIVERGING = LinearSegmentedColormap.from_list(
    "violet_div",
    ["#CDBBEA", "#F7F4FC", "#8F6DCE"],
)

BAR_RAMP = RAMP[1:]


def _shades(n):
    if n <= 1:
        return [BAR_RAMP[len(BAR_RAMP) // 2]]
    last = len(BAR_RAMP) - 1
    return [BAR_RAMP[round(i * last / (n - 1))] for i in range(n)]


GROUP_COLORS = {}
for _columns in GROUP_COLUMNS.values():
    # First column is darkest, residual "other_*" (listed last) is lightest.
    for _name, _color in zip(_columns, reversed(_shades(len(_columns)))):
        GROUP_COLORS[_name] = _color

GROUP_COLORS["no_identity"] = RAMP[0]

METHOD_COLORS = {
    "baseline": RAMP[1],
    "cl": RAMP[3],
    "contrastive": RAMP[3],
    "ours": RAMP[-1],
}


def apply_theme():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "axes.labelweight": "regular",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "text.color": "black",
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.bottom": True,
        "axes.spines.left": True,
        "axes.grid": False,
        "lines.linewidth": 1.4,
        "patch.linewidth": 0.0,
        "axes.formatter.use_mathtext": True,
        # Scientific notation only outside [0.01, 100]. Rates near 0.3 stay
        # as 0.3; counts like 50,000 become a one-digit mantissa with ×10^n.
        "axes.formatter.limits": (-2, 2),
        "axes.formatter.useoffset": True,
        "axes.unicode_minus": False,
        "axes.prop_cycle": cycler(color=list(reversed(RAMP[1:]))),
    })


def group_color(name):
    if name in GROUP_COLORS:
        return GROUP_COLORS[name]
    if name.startswith("other_") or name == "no_identity":
        return RAMP[0]
    return RAMP[3]


def method_color(name):
    key = name.lower()
    if key in METHOD_COLORS:
        return METHOD_COLORS[key]
    if "ours" in key:
        return METHOD_COLORS["ours"]
    if "base" in key:
        return METHOD_COLORS["baseline"]
    if "contrast" in key or key == "cl":
        return METHOD_COLORS["cl"]
    return None


def method_palette(names):
    colors = []
    spare = list(reversed(RAMP[1:]))
    cursor = 0
    for name in names:
        chosen = method_color(name)
        if chosen is None:
            chosen = spare[cursor % len(spare)]
            cursor += 1
        colors.append(chosen)
    return colors


def display_name(column):
    return column.replace("_", " ")
