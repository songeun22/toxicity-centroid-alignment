"""Figures. Styling lives in tools.theme. Plots do not carry titles."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator, ScalarFormatter

from tools.theme import CMAP_DIVERGING, CMAP_SEQUENTIAL, RAMP, apply_theme, display_name, group_color, method_palette

apply_theme()


def _park_scale(axis):
    """Put ×10ⁿ above the frame. The axis name stays a name."""
    for which in ("x", "y"):
        target = axis.xaxis if which == "x" else axis.yaxis
        formatter = target.get_major_formatter()
        order = int(getattr(formatter, "orderOfMagnitude", 0) or 0)
        if order == 0:
            continue
        target.get_offset_text().set_visible(False)
        label = rf"$\times 10^{{{order}}}$"
        if which == "x":
            axis.text(
                1.0, 1.01, label,
                transform=axis.transAxes,
                ha="right", va="bottom",
                fontsize=8.5, color="black", clip_on=False,
            )
        else:
            axis.text(
                0.0, 1.01, label,
                transform=axis.transAxes,
                ha="left", va="bottom",
                fontsize=8.5, color="black", clip_on=False,
            )


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for axis in fig.axes:
        _park_scale(axis)
    fig.savefig(path)
    if path.suffix.lower() == ".png":
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Wrote {path}")


def frame_axis(axis):
    """Closed black rectangle. Tick text stays black and one size."""
    axis.set_frame_on(True)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.8)
    axis.tick_params(axis="both", which="both", colors="black", labelsize=8.5, width=0.8, length=3.5)
    axis.xaxis.label.set_color("black")
    axis.yaxis.label.set_color("black")
    axis.xaxis.label.set_size(10)
    axis.yaxis.label.set_size(10)
    axis.grid(False)
    for text in axis.get_xticklabels() + axis.get_yticklabels():
        text.set_color("black")
        text.set_fontsize(8.5)


def _count_limit(ceiling):
    """Upper limit and step whose mantissas stay within a few one-digit ticks."""
    padded = max(ceiling * 1.08, 1.0)
    magnitude = 10 ** np.floor(np.log10(padded))
    step = magnitude
    for factor in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5):
        candidate = factor * magnitude
        if 3 <= np.ceil(padded / candidate) <= 6:
            step = candidate
            break
    limit = np.ceil(padded / step) * step
    return float(limit), float(step)


def compact_ticks(axis, which):
    """Mantissa on the ticks, one ×10^n, when values leave [0.01, 100]."""
    target = axis.xaxis if which == "x" else axis.yaxis
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-2, 2))
    formatter.set_useOffset(True)
    target.set_major_formatter(formatter)
    offset = target.get_offset_text()
    offset.set_color("black")
    offset.set_fontsize(8.5)


def _group_order(report):
    order = [
        name
        for name, metrics in report["subgroup"].items()
        if name != "no_identity" and metrics["n_samples"] > 0
    ]
    no_identity = report["subgroup"].get("no_identity")
    if no_identity and no_identity["n_samples"] > 0:
        order.append("no_identity")
    return order


def _style_colorbar(axis):
    colorbar = axis.collections[0].colorbar
    if colorbar is None:
        return
    colorbar.outline.set_edgecolor("black")
    colorbar.outline.set_linewidth(0.8)
    colorbar.ax.tick_params(colors="black", labelsize=8.5, width=0.8, length=3.5)
    colorbar.ax.yaxis.label.set_color("black")
    colorbar.ax.yaxis.label.set_size(10)


def plot_subgroup_metrics(reports, group, path):
    names = list(reports)
    order = _group_order(reports[names[0]])
    if not order:
        return
    colors = method_palette(names)
    metric_names = ["FPR", "TPR", "accuracy", "f1"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    x = np.arange(len(order))
    width = 0.8 / len(names)
    for axis, metric in zip(axes.ravel(), metric_names):
        for index, name in enumerate(names):
            values = [reports[name]["subgroup"][group_name][metric] for group_name in order]
            offset = (index - (len(names) - 1) / 2) * width
            axis.bar(x + offset, values, width * 0.92, label=name, color=colors[index], linewidth=0)
        axis.set_ylabel(metric)
        axis.set_xticks(x)
        axis.set_xticklabels([display_name(name) for name in order], rotation=40, ha="right")
        axis.set_ylim(bottom=0)
        axis.legend(loc="upper right")
        compact_ticks(axis, "y")
        frame_axis(axis)
    fig.tight_layout()
    save_figure(fig, path)


def plot_fairness_comparison(reports, group, path):
    names = list(reports)
    if any(reports[name]["fairness"] is None for name in names):
        return
    colors = method_palette(names)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2))
    panels = (
        (axes[0], ["FPR_gap", "TPR_gap"]),
        (axes[1], ["FPR_range", "TPR_range"]),
    )
    for axis, keys in panels:
        x = np.arange(len(keys))
        width = 0.8 / len(names)
        for index, name in enumerate(names):
            values = [reports[name]["fairness"][key] for key in keys]
            offset = (index - (len(names) - 1) / 2) * width
            axis.bar(x + offset, values, width * 0.92, label=name, color=colors[index], linewidth=0)
        axis.set_xticks(x)
        axis.set_xticklabels(keys)
        axis.set_ylim(bottom=0)
        axis.legend(loc="upper right")
        compact_ticks(axis, "y")
        frame_axis(axis)
    fig.tight_layout()
    save_figure(fig, path)


def plot_pairwise_fpr(reports, group, path):
    named = [(name, report["fairness"]) for name, report in reports.items() if report["fairness"]]
    if not named:
        return
    span = max(np.max(np.abs(fairness["FPR_pairwise"])) for _, fairness in named)
    span = max(float(span), 1e-3)
    fig, axes = plt.subplots(1, len(named), figsize=(3.4 * len(named), 3.6), squeeze=False)
    for axis, (name, fairness) in zip(axes[0], named):
        labels = [display_name(item) for item in fairness["groups"]]
        sns.heatmap(
            np.asarray(fairness["FPR_pairwise"], dtype=float),
            annot=True,
            fmt=".2f",
            xticklabels=labels,
            yticklabels=labels,
            cmap=CMAP_DIVERGING,
            center=0,
            vmin=-span,
            vmax=span,
            linewidths=0.4,
            linecolor="white",
            cbar_kws={"shrink": 0.8},
            annot_kws={"size": 8.5, "color": "black"},
            ax=axis,
        )
        axis.set_ylabel(name)
        axis.tick_params(axis="x", rotation=40)
        frame_axis(axis)
        _style_colorbar(axis)
    fig.tight_layout()
    save_figure(fig, path)


def plot_distance_matrix(distance, labels, path, title=None):
    if not labels:
        return
    matrix = np.asarray(distance, dtype=float)
    fig, axis = plt.subplots(figsize=(5.4, 4.6))
    shown = [display_name(label) for label in labels]
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        xticklabels=shown,
        yticklabels=shown,
        cmap=CMAP_SEQUENTIAL,
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "L2"},
        annot_kws={"size": 8.5, "color": "black"},
        ax=axis,
    )
    axis.tick_params(axis="x", rotation=40)
    frame_axis(axis)
    _style_colorbar(axis)
    fig.tight_layout()
    save_figure(fig, path)


def _horizontal_panels(panels, value_key, path, xlabel, reference=None, as_percent=False):
    families = list(panels)
    fig, axes = plt.subplots(1, len(families), figsize=(7.4, 4.6), sharex=False)
    if len(families) == 1:
        axes = [axes]
    for axis, (_family, rows) in zip(axes, panels.items()):
        ordered = sorted(rows, key=lambda row: row[value_key])
        labels = [display_name(row["name"]) for row in ordered]
        raw = [row[value_key] for row in ordered]
        values = [value * 100 if as_percent else value for value in raw]
        line = None if reference is None else (reference * 100 if as_percent else reference)
        colors = [group_color(row["name"]) for row in ordered]
        positions = np.arange(len(ordered))
        axis.barh(positions, values, color=colors, height=0.72, linewidth=0)
        axis.set_yticks(positions)
        axis.set_yticklabels(labels)
        ceiling = max(values + ([line] if line is not None else [0.0]))
        if as_percent:
            axis.set_xlim(0, ceiling * 1.28)
        else:
            limit, step = _count_limit(ceiling)
            axis.set_xlim(0, limit)
            axis.xaxis.set_major_locator(MultipleLocator(step))
        axis.set_xlabel(xlabel)
        if as_percent:
            for position, value in zip(positions, values):
                axis.text(
                    value,
                    position,
                    f"  {value:.1f}",
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color="black",
                )
        if line is not None:
            axis.axvline(line, color="black", linestyle="--", linewidth=0.9)
        compact_ticks(axis, "x")
        frame_axis(axis)
    if reference is not None:
        fig.legend(
            handles=[
                plt.Line2D(
                    [0],
                    [0],
                    color="black",
                    linestyle="--",
                    linewidth=0.9,
                    label=f"no identity ({reference * 100:.1f}%)",
                )
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=1,
        )
    fig.tight_layout()
    save_figure(fig, path)


def plot_tsne(embeddings, labels, toxicity, path, seed=42, max_points=2000):
    """PCA to 50, then cosine t-SNE. At most max_points rows, matching the old sample."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels)
    toxicity = np.asarray(toxicity, dtype=float)
    count = len(embeddings)
    if count < 4:
        print(f"Skip t-SNE, only {count} embeddings.")
        return
    generator = np.random.default_rng(seed)
    chosen = np.arange(count)
    if count > max_points:
        chosen = np.sort(generator.choice(count, size=max_points, replace=False))
    points = embeddings[chosen]
    label_sample = labels[chosen]
    toxicity_sample = toxicity[chosen]
    components = min(50, points.shape[0] - 1, points.shape[1])
    reduced = PCA(n_components=components, random_state=seed).fit_transform(points)
    init = PCA(n_components=2, random_state=seed).fit_transform(reduced)
    init = init / (np.std(init[:, 0]) + 1e-12) * 1e-4
    perplexity = min(5.0, (points.shape[0] - 1) / 3.0)
    coordinates = TSNE(
        n_components=2,
        metric="cosine",
        perplexity=perplexity,
        init=init,
        random_state=seed,
        learning_rate="auto",
    ).fit_transform(reduced)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    toxic = label_sample == 1
    axes[0].scatter(
        coordinates[~toxic, 0], coordinates[~toxic, 1],
        s=10, c=RAMP[1], linewidths=0, alpha=0.85, label="non-toxic", rasterized=True,
    )
    axes[0].scatter(
        coordinates[toxic, 0], coordinates[toxic, 1],
        s=10, c=RAMP[-1], linewidths=0, alpha=0.85, label="toxic", rasterized=True,
    )
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    artist = axes[1].scatter(
        coordinates[:, 0], coordinates[:, 1],
        s=10, c=toxicity_sample,
        cmap=LinearSegmentedColormap.from_list("violet_full", list(RAMP)),
        linewidths=0, alpha=0.85, rasterized=True,
    )
    colorbar = fig.colorbar(artist, ax=axes[1], shrink=0.85, pad=0.02)
    colorbar.set_label("Toxicity", color="black", size=10)
    colorbar.outline.set_edgecolor("black")
    colorbar.outline.set_linewidth(0.8)
    colorbar.ax.tick_params(colors="black", labelsize=8.5, width=0.8, length=3.5)
    for axis in axes:
        axis.set_xlabel("t-SNE 1")
        axis.set_ylabel("t-SNE 2")
        axis.set_aspect("equal", adjustable="datalim")
        compact_ticks(axis, "x")
        compact_ticks(axis, "y")
        frame_axis(axis)
    fig.tight_layout()
    save_figure(fig, path)


def plot_mention_counts(panels, path):
    _horizontal_panels(panels, "n", path, "Annotated comments")


def plot_toxicity_rates(panels, reference, path):
    _horizontal_panels(
        panels,
        "toxic_rate",
        path,
        "Toxic share (%)",
        reference=reference,
        as_percent=True,
    )


def plot_cooccurrence(matrices, path):
    families = list(matrices)
    fig, axes = plt.subplots(len(families), 1, figsize=(5.6, 3.7 * len(families)))
    if len(families) == 1:
        axes = [axes]
    for axis, (_family, payload) in zip(axes, matrices.items()):
        labels = [display_name(name) for name in payload["names"]]
        matrix = np.asarray(payload["matrix"], dtype=float)
        off = matrix.copy()
        np.fill_diagonal(off, 0.0)
        vmax = max(0.25, float(np.nanmax(off)) if off.size else 0.25)
        sns.heatmap(
            matrix,
            mask=np.eye(len(labels), dtype=bool),
            annot=True,
            fmt=".2f",
            xticklabels=labels,
            yticklabels=labels,
            cmap=CMAP_SEQUENTIAL,
            vmin=0,
            vmax=vmax,
            linewidths=0.4,
            linecolor="white",
            cbar_kws={"shrink": 0.75, "label": "P(column | row)"},
            annot_kws={"size": 8.5, "color": "black"},
            ax=axis,
        )
        axis.tick_params(axis="x", rotation=35)
        frame_axis(axis)
        _style_colorbar(axis)
    fig.tight_layout()
    save_figure(fig, path)
