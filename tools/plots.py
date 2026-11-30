"""Figures. Styling lives in tools.theme. Plots do not carry titles."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator, ScalarFormatter

from data.identities import GROUP_COLUMNS
from tools.theme import (
    CMAP_DIVERGING,
    CMAP_SEQUENTIAL,
    RAMP,
    apply_theme,
    display_name,
    group_color,
    method_color,
    method_palette,
)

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


def _figure_legend(fig, axis):
    """One legend row above all panels, clear of the bars."""
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(labels),
        frameon=False,
    )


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
            axis.bar(
                x + offset,
                values,
                width * 0.92,
                label=name,
                color=colors[index],
                edgecolor="black",
                linewidth=0.6,
            )
        axis.set_ylabel(metric)
        axis.set_xticks(x)
        axis.set_xticklabels([display_name(name) for name in order], rotation=40, ha="right")
        axis.set_ylim(bottom=0)
        compact_ticks(axis, "y")
        frame_axis(axis)
    _figure_legend(fig, axes[0, 0])
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, path)


def plot_fairness_comparison(reports, group, path):
    names = list(reports)
    if any(reports[name]["fairness"] is None for name in names):
        return
    colors = method_palette(names)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2))
    panels = (
        (axes[0], ["FPR_gap", "TPR_gap"], "Gap to other groups (RMS)"),
        (axes[1], ["FPR_range", "TPR_range"], "Range (max − min)"),
    )
    for axis, keys, ylabel in panels:
        x = np.arange(len(keys))
        width = 0.8 / len(names)
        for index, name in enumerate(names):
            values = [reports[name]["fairness"][key] for key in keys]
            offset = (index - (len(names) - 1) / 2) * width
            axis.bar(
                x + offset,
                values,
                width * 0.92,
                label=name,
                color=colors[index],
                edgecolor="black",
                linewidth=0.6,
            )
        axis.set_ylabel(ylabel)
        axis.set_xticks(x)
        axis.set_xticklabels(keys)
        axis.set_ylim(bottom=0)
        compact_ticks(axis, "y")
        frame_axis(axis)
    _figure_legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_figure(fig, path)


def _fpr_difference(fairness, order):
    """FPR(row) - FPR(column), upper triangle only.

    Rows drop the last group and columns drop the first, so no row or
    column is empty. The lower triangle repeats the upper with the sign
    flipped and is masked.
    """
    fpr = fairness["FPR"]
    matrix = np.array(
        [[fpr[row] - fpr[col] for col in order[1:]] for row in order[:-1]]
    )
    return matrix, np.tril(np.ones_like(matrix, dtype=bool), k=-1)


def plot_pairwise_fpr(reports, group, path):
    """Rows sorted by the first method's FPR, so its cells are all >= 0."""
    named = [
        (name, report["fairness"])
        for name, report in reports.items()
        if report["fairness"]
    ]
    if not named:
        return
    first = named[0][1]
    order = sorted(first["groups"], key=lambda name: -first["FPR"][name])
    if len(order) < 2:
        return
    cells = 0.8 * (len(order) - 1)
    span = max(
        float(np.max(np.abs(_fpr_difference(fairness, order)[0])))
        for _, fairness in named
    )
    span = max(span, 1e-3)
    fig, axes = plt.subplots(
        1,
        len(named),
        figsize=((cells + 2.0) * len(named) + 1.0, cells + 1.9),
        squeeze=False,
    )
    for index, (axis, (name, fairness)) in enumerate(zip(axes[0], named)):
        matrix, mask = _fpr_difference(fairness, order)
        last = index == len(named) - 1
        sns.heatmap(
            matrix,
            mask=mask,
            annot=True,
            fmt="+.3f",
            xticklabels=[display_name(item) for item in order[1:]],
            yticklabels=[display_name(item) for item in order[:-1]],
            cmap=CMAP_DIVERGING,
            center=0,
            vmin=-span,
            vmax=span,
            linewidths=0.4,
            linecolor="white",
            cbar=last,
            cbar_kws={"shrink": 0.8, "label": "FPR(row) − FPR(column)"},
            annot_kws={"size": 8.5, "color": "black"},
            ax=axis,
        )
        axis.set_xlabel(display_name(name))
        axis.tick_params(axis="x", rotation=40)
        axis.tick_params(axis="y", rotation=0)
        frame_axis(axis)
        if last:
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


def _tsne_coordinates(embeddings, seed, max_points):
    """PCA to 50, then cosine t-SNE. At most max_points rows."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    embeddings = np.asarray(embeddings)
    count = len(embeddings)
    if count < 4:
        return None, None
    generator = np.random.default_rng(seed)
    chosen = np.arange(count)
    if count > max_points:
        chosen = np.sort(generator.choice(count, size=max_points, replace=False))
    points = embeddings[chosen]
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
    return coordinates, chosen


def _legend_order(names):
    present = set(np.asarray(names).tolist())
    ordered = [column for columns in GROUP_COLUMNS.values() for column in columns]
    ordered.append("no_identity")
    return [name for name in ordered if name in present]


def plot_tsne(embeddings, toxicity, path, seed=42, max_points=2000):
    """PCA to 50, then cosine t-SNE, colored by toxicity score.

    At most max_points rows, matching the old sample.
    """
    coordinates, chosen = _tsne_coordinates(embeddings, seed, max_points)
    if coordinates is None:
        print(f"Skip t-SNE, only {len(embeddings)} embeddings.")
        return
    toxicity = np.asarray(toxicity, dtype=float)[chosen]
    fig, axis = plt.subplots(figsize=(4.4, 3.6))
    artist = axis.scatter(
        coordinates[:, 0], coordinates[:, 1],
        s=10, c=toxicity,
        cmap=LinearSegmentedColormap.from_list("violet_full", list(RAMP)),
        linewidths=0, alpha=0.85, rasterized=True,
    )
    colorbar = fig.colorbar(artist, ax=axis, shrink=0.85, pad=0.02)
    colorbar.set_label("Toxicity", color="black", size=10)
    colorbar.outline.set_edgecolor("black")
    colorbar.outline.set_linewidth(0.8)
    colorbar.ax.tick_params(
        colors="black", labelsize=8.5, width=0.8, length=3.5
    )
    axis.set_xlabel("t-SNE 1")
    axis.set_ylabel("t-SNE 2")
    axis.set_aspect("equal", adjustable="datalim")
    compact_ticks(axis, "x")
    compact_ticks(axis, "y")
    frame_axis(axis)
    fig.tight_layout()
    save_figure(fig, path)


def plot_tsne_groups(embeddings, names, path, seed=42, max_points=2000):
    """Same t-SNE, one color per identity. names aligns with rows."""
    coordinates, chosen = _tsne_coordinates(embeddings, seed, max_points)
    if coordinates is None:
        print(f"Skip t-SNE, only {len(embeddings)} embeddings.")
        return
    names = np.asarray(names)[chosen]
    fig, axis = plt.subplots(figsize=(5.6, 4.4))
    order = _legend_order(names)
    for name in order:
        mask = names == name
        axis.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=10,
            c=group_color(str(name)),
            linewidths=0,
            alpha=0.85,
            label=display_name(str(name)),
            rasterized=True,
        )
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=min(4, len(order)),
        frameon=False,
    )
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


def _summary_value(report, *keys):
    cursor = report
    for key in keys:
        cursor = cursor[key]
    return float(cursor)


def plot_method_summary(reports, path):
    """Accuracy and FPR gap, one outlined bar per method."""
    preferred = ("baseline", "cl", "ours")
    names = [name for name in preferred if name in reports]
    names.extend(name for name in reports if name not in names)
    if len(names) < 2:
        return
    if any(reports[name]["fairness"] is None for name in names):
        return
    colors = method_palette(names)
    panels = (
        ("accuracy", ("overall", "accuracy")),
        ("FPR gap", ("fairness", "FPR_gap")),
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2))
    x = np.arange(len(names))
    labels = [display_name(name) for name in names]
    for axis, (ylabel, keys) in zip(axes, panels):
        values = [_summary_value(reports[name], *keys) for name in names]
        axis.bar(
            x,
            values,
            width=0.62,
            color=colors,
            edgecolor="black",
            linewidth=0.6,
        )
        axis.set_ylabel(ylabel)
        axis.set_xticks(x)
        axis.set_xticklabels(labels)
        axis.set_ylim(bottom=0)
        compact_ticks(axis, "y")
        frame_axis(axis)
    fig.tight_layout()
    save_figure(fig, path)


def _residual_distance(tas, distance):
    """Chord length of unit centroids after removing the v_t component."""
    values = np.asarray(tas, dtype=float)
    chord = np.asarray(distance, dtype=float)
    gap = values[:, None] - values[None, :]
    squared = np.clip(chord ** 2 - gap ** 2, 0.0, None)
    return np.sqrt(squared)


def _leading_axis(distance):
    """Classical MDS, one axis. The largest |coordinate| is positive."""
    size = distance.shape[0]
    if size < 2:
        return np.zeros(size)
    squared = np.square(np.asarray(distance, dtype=float))
    center = np.eye(size) - np.ones((size, size)) / size
    gram = -0.5 * center @ squared @ center
    gram = 0.5 * (gram + gram.T)
    values, vectors = np.linalg.eigh(gram)
    index = int(np.argmax(values))
    scale = np.sqrt(max(float(values[index]), 0.0))
    coordinate = vectors[:, index] * scale
    peak = int(np.argmax(np.abs(coordinate)))
    if coordinate[peak] < 0:
        coordinate = -coordinate
    return coordinate


def _plane_points(payload):
    names = list(payload["groups"])
    tas = np.array(
        [payload["tas"][name] for name in names], dtype=float,
    )
    residual = _residual_distance(tas, payload["distance"])
    return names, tas, _leading_axis(residual)


def _plane_label(name):
    text = display_name(name)
    if " or " in text:
        return text.replace(" or ", "\nor ")
    return text


def _shared_plane_limits(points):
    xs = np.concatenate([item[1] for item in points])
    ys = np.concatenate([item[2] for item in points])
    x_span = max(float(xs.max() - xs.min()), 1e-3)
    y_span = max(float(ys.max() - ys.min()), 1e-3)
    return (
        (float(xs.min() - 0.12 * x_span), float(xs.max() + 0.55 * x_span)),
        (float(ys.min() - 0.18 * y_span), float(ys.max() + 0.18 * y_span)),
    )


def _draw_plane(axis, family, names, xs, ys, xlim, ylim):
    for name, x, y in zip(names, xs, ys):
        axis.scatter(
            x, y, s=42, color=group_color(name),
            edgecolors="black", linewidths=0.6, zorder=3,
        )
        axis.annotate(
            _plane_label(name),
            (x, y),
            textcoords="offset points",
            xytext=(4, 0),
            va="center",
            ha="left",
            fontsize=7.5,
            color="black",
            zorder=4,
        )
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel(r"$\cos(c_g, v_t)$")
    axis.text(
        0.04, 0.96, family,
        transform=axis.transAxes,
        ha="left", va="top", fontsize=10, color="black",
    )
    compact_ticks(axis, "x")
    compact_ticks(axis, "y")
    frame_axis(axis)


def plot_centroid_plane(families, path):
    """Non-toxic centroids. x is TAS, y is the leading orthogonal axis.

    families is (name, nontoxic dict with groups, tas, distance).
    Limits are shared so a gap is the same length in every panel.
    """
    points = [_plane_points(payload) for _family, payload in families]
    xlim, ylim = _shared_plane_limits(points)
    fig, axes = plt.subplots(
        1, len(families), figsize=(2.7 * len(families), 3.6),
    )
    if len(families) == 1:
        axes = [axes]
    for axis, (family, _payload), (names, xs, ys) in zip(
        axes, families, points,
    ):
        _draw_plane(axis, family, names, xs, ys, xlim, ylim)
    axes[0].set_ylabel(r"orthogonal to $v_t$")
    fig.tight_layout()
    save_figure(fig, path)


def plot_pretrained_tas(families, path):
    """Non-toxic centroid TAS. Each family is a row of dots on v_t."""
    fig, axes = plt.subplots(
        len(families),
        1,
        figsize=(6.2, 1.55 * len(families)),
        sharex=True,
    )
    if len(families) == 1:
        axes = [axes]
    for axis, (family, mapping) in zip(axes, families):
        names = list(mapping)
        for index, name in enumerate(names):
            axis.scatter(
                mapping[name],
                index,
                s=42,
                color=group_color(name),
                edgecolors="black",
                linewidths=0.6,
                zorder=3,
            )
        axis.set_yticks(range(len(names)))
        axis.set_yticklabels([display_name(name) for name in names])
        axis.set_ylabel(family)
        axis.set_ylim(-0.6, len(names) - 0.4)
        compact_ticks(axis, "x")
        frame_axis(axis)
    axes[-1].set_xlabel(r"TAS  $\cos(c_g, v_t)$")
    axes[-1].set_xlim(left=0)
    fig.tight_layout()
    save_figure(fig, path)


def plot_pretrained_tas_bars(families, path):
    """Non-toxic TAS, one panel per family. Fill is the group color."""
    fig, axes = plt.subplots(1, len(families), figsize=(3.1 * len(families), 3.3))
    if len(families) == 1:
        axes = [axes]
    for axis, (family, mapping) in zip(axes, families):
        names = list(mapping)
        values = [mapping[name] for name in names]
        colors = [group_color(name) for name in names]
        x = np.arange(len(names))
        axis.bar(
            x,
            values,
            width=0.72,
            color=colors,
            edgecolor="black",
            linewidth=0.6,
        )
        axis.set_ylabel("TAS")
        axis.set_xticks(x)
        axis.set_xticklabels(
            [display_name(name) for name in names],
            rotation=40,
            ha="right",
        )
        axis.set_ylim(bottom=0)
        compact_ticks(axis, "y")
        frame_axis(axis)
    fig.tight_layout()
    save_figure(fig, path)


def plot_valid_loss_time(series, path):
    """series items are (label, hours, losses). Color follows the method."""
    if not series:
        return
    fig, axis = plt.subplots(figsize=(6.2, 3.4))
    for label, hours, losses in series:
        color = method_color(label.split()[0]) or RAMP[3]
        axis.plot(
            hours,
            losses,
            color=color,
            marker="o",
            markersize=5.5,
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=label,
        )
    axis.set_xlabel("hours")
    axis.set_ylabel("valid loss")
    axis.legend(loc="best")
    compact_ticks(axis, "y")
    frame_axis(axis)
    fig.tight_layout()
    save_figure(fig, path)


FAMILY_PANELS = (
    ("Accuracy", ("overall", "accuracy")),
    ("FPR gap", ("fairness", "FPR_gap")),
    ("TPR gap", ("fairness", "TPR_gap")),
)


def _method_bars(axis, x, values, width, name):
    """Outlined bar. Ours carries a thick white hatch over its fill.

    Returns a tuple of bar containers, last one outlined. The legend
    overlays them, so the ours swatch shows the hatch and the outline.
    """
    color = method_color(name) or RAMP[3]
    if "ours" not in name.lower():
        return (axis.bar(
            x, values, width, color=color, edgecolor="black", linewidth=0.6
        ),)
    with plt.rc_context({"hatch.linewidth": 2.2}):
        fill = axis.bar(
            x, values, width, color=color, hatch="//",
            edgecolor="white", linewidth=0,
        )
    outline = axis.bar(
        x, values, width, fill=False, edgecolor="black", linewidth=0.6
    )
    return fill, outline


def _label_headroom(axis, top):
    """Room above the tallest bar for its label, ticks only up to the data.

    Without the tick trim, accuracy near 1 shows a 1.2 tick that no
    value can reach.
    """
    axis.set_ylim(0, top * 1.25)
    ticks = [tick for tick in axis.get_yticks() if tick <= top * 1.05]
    axis.set_yticks(ticks)
    axis.set_ylim(0, top * 1.25)


def plot_family_comparison(reports, path):
    """reports[family][method] -> one bar group per family, per metric."""
    families = list(reports)
    methods = list(reports[families[0]])
    fig, axes = plt.subplots(1, len(FAMILY_PANELS), figsize=(9.6, 3.4))
    x = np.arange(len(families))
    width = 0.8 / len(methods)
    for axis, (ylabel, keys) in zip(axes, FAMILY_PANELS):
        handles = []
        top = 0.0
        for index, name in enumerate(methods):
            values = [
                _summary_value(reports[family][name], *keys)
                for family in families
            ]
            top = max(top, max(values))
            offset = (index - (len(methods) - 1) / 2) * width
            handle = _method_bars(axis, x + offset, values, width * 0.92, name)
            handles.append(handle)
            axis.bar_label(
                handle[-1], fmt="%.3f", fontsize=6.5, padding=2, rotation=90
            )
        axis.set_ylabel(ylabel)
        axis.set_xticks(x)
        axis.set_xticklabels(families)
        _label_headroom(axis, top)
        # Plain decimals, so ticks read the same as the bar labels.
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        frame_axis(axis)
    fig.legend(
        handles, methods, loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=len(methods), frameon=False, handlelength=2.4, handleheight=1.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_figure(fig, path)
