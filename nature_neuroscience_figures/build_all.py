#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm
from PIL import Image
from scipy import stats
from scipy.linalg import orthogonal_procrustes
from sklearn.manifold import MDS

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from nature_neuroscience_figures.data import RepositoryData
    from nature_neuroscience_figures.leida import recompute_leida
    from nature_neuroscience_figures.stats import bh_fdr, holm_adjust, independent_effect_difference, paired_contrast, standardized_within_study
    from nature_neuroscience_figures.style import (
        COLORS,
        DISPLAY_CONDITION,
        FULL_WIDTH,
        NETWORK_LABELS,
        NETWORKS,
        apply_style,
        clean_axis,
        export_figure,
        panel_label,
    )
else:
    from .data import RepositoryData
    from .leida import recompute_leida
    from .stats import bh_fdr, holm_adjust, independent_effect_difference, paired_contrast, standardized_within_study
    from .style import COLORS, DISPLAY_CONDITION, FULL_WIDTH, NETWORK_LABELS, NETWORKS, apply_style, clean_axis, export_figure, panel_label


ROOT = Path(__file__).resolve().parents[2]
SURF_L = ROOT / "Gordon333/S1200.L.inflated_MSMAll.32k_fs_LR.surf.gii"
SURF_R = ROOT / "Gordon333/S1200.R.inflated_MSMAll.32k_fs_LR.surf.gii"
GORDON_LABELS = ROOT / "Gordon333/Gordon333.32k_fs_LR.dlabel.nii"


class BuildContext:
    def __init__(self, root: Path, output: Path, seed: int, force_leida: bool):
        self.root = root
        self.output = output
        self.fig_dir = output / "figures"
        self.source_dir = output / "source_data"
        self.stats_dir = output / "statistics"
        self.cache_dir = output / "cache"
        for path in [self.fig_dir, self.source_dir, self.stats_dir, self.cache_dir]:
            path.mkdir(parents=True, exist_ok=True)
        self.data = RepositoryData(root)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.force_leida = force_leida
        self.all_stats: list[dict[str, object]] = []

    def save_source(self, number: int, frames: list[tuple[str, pd.DataFrame]]) -> None:
        normalized = []
        for panel, frame in frames:
            temp = frame.copy()
            if temp.empty:
                continue
            temp.insert(0, "Panel", panel)
            normalized.append(temp)
        pd.concat(normalized, ignore_index=True, sort=False).to_csv(self.source_dir / f"Fig{number}.csv", index=False)

    def save_stats(self, number: int, rows: list[dict[str, object]]) -> None:
        frame = pd.DataFrame(rows)
        frame.insert(0, "Figure", number)
        frame.to_csv(self.stats_dir / f"Fig{number}_statistics.csv", index=False)
        self.all_stats.extend(frame.to_dict("records"))


def title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", pad=4)


def paired_plot(ax: plt.Axes, data: pd.DataFrame, value: str, ylabel: str, a: str = "Psychedelic", b: str = "Placebo") -> pd.DataFrame:
    work = data.loc[data["Condition"].isin([b, a]), ["SubjectID", "Condition", value]].dropna()
    work = work.groupby(["SubjectID", "Condition"], as_index=False)[value].mean()
    wide = work.pivot(index="SubjectID", columns="Condition", values=value).dropna()
    for _, row in wide.iterrows():
        ax.plot([0, 1], [row[b], row[a]], color="#B7B7B7", linewidth=0.65, zorder=1)
    ax.scatter(np.zeros(len(wide)), wide[b], s=18, color=COLORS["Placebo"], edgecolor="white", linewidth=0.35, zorder=3)
    ax.scatter(np.ones(len(wide)), wide[a], s=18, color=COLORS["Psychedelic"], edgecolor="white", linewidth=0.35, zorder=3)
    ax.set_xticks([0, 1], ["MPH", "PSI"])
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.35, 1.35)
    clean_axis(ax)
    return wide.reset_index()


def forest(ax: plt.Axes, rows: pd.DataFrame, label_col: str = "metric", color_col: str | None = None, xlabel: str = "Estimated change") -> None:
    rows = rows.reset_index(drop=True)
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color="#8A8A8A", linewidth=0.65, zorder=0)
    colors = [COLORS.get(str(value), "#333333") for value in rows[color_col]] if color_col else ["#333333"] * len(rows)
    for yi, (_, row), color in zip(y, rows.iterrows(), colors):
        ax.plot([row.ci_low, row.ci_high], [yi, yi], color=color, linewidth=1.2, solid_capstyle="round")
        ax.scatter(row.estimate, yi, s=21, color=color, edgecolor="white", linewidth=0.35, zorder=3)
    ax.set_yticks(y, rows[label_col])
    ax.set_xlabel(xlabel)
    clean_axis(ax, grid=True)


def _surface_array(cifti_path: Path) -> tuple[np.ndarray, np.ndarray]:
    image = nib.load(str(cifti_path))
    data = np.asarray(image.get_fdata()).squeeze()
    axis = image.header.get_axis(1)
    surfaces = {}
    for structure, slc, model in axis.iter_structures():
        if "CORTEX_LEFT" in structure:
            dense = np.full(model.nvertices["CIFTI_STRUCTURE_CORTEX_LEFT"], np.nan)
            dense[model.vertex] = data[slc]
            surfaces["left"] = dense
        elif "CORTEX_RIGHT" in structure:
            dense = np.full(model.nvertices["CIFTI_STRUCTURE_CORTEX_RIGHT"], np.nan)
            dense[model.vertex] = data[slc]
            surfaces["right"] = dense
    return surfaces["left"], surfaces["right"]


def _parcel_surface(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels_l, labels_r = _surface_array(GORDON_LABELS)
    output = []
    for labels in [labels_l, labels_r]:
        mapped = np.full_like(labels, np.nan, dtype=float)
        integer = np.nan_to_num(labels, nan=0).astype(int)
        valid = (integer >= 1) & (integer <= len(values))
        mapped[valid] = values[integer[valid] - 1]
        output.append(mapped)
    return output[0], output[1]


def render_surface_asset(left: np.ndarray, right: np.ndarray, path: Path, views: int = 4) -> Path:
    if path.exists():
        return path
    from nilearn import plotting

    finite = np.concatenate([left[np.isfinite(left)], right[np.isfinite(right)]])
    bound = float(np.quantile(np.abs(finite), 0.98)) if finite.size else 1.0
    bound = max(bound, 1e-6)
    specs = [(left, SURF_L, "left", "lateral"), (right, SURF_R, "right", "lateral")]
    if views == 4:
        specs += [(left, SURF_L, "left", "medial"), (right, SURF_R, "right", "medial")]
    rendered = []
    for index, (values, mesh, hemi, view) in enumerate(specs):
        piece = path.with_name(f"{path.stem}_{index}.png")
        fig = plt.figure(figsize=(2.8, 2.0))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        plotting.plot_surf_stat_map(str(mesh), values, hemi=hemi, view=view, axes=ax, colorbar=False, cmap="RdBu_r", vmin=-bound, vmax=bound, bg_on_data=True, darkness=0.35)
        ax.set_axis_off()
        fig.subplots_adjust(0, 0, 1, 1)
        fig.savefig(piece, dpi=180, transparent=True, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        rendered.append(Image.open(piece).convert("RGBA"))
    cell_w = max(image.width for image in rendered)
    cell_h = max(image.height for image in rendered)
    columns = 2
    rows = math.ceil(len(rendered) / columns)
    canvas = Image.new("RGBA", (columns * cell_w, rows * cell_h), "white")
    for index, image in enumerate(rendered):
        canvas.alpha_composite(image, ((index % columns) * cell_w, (index // columns) * cell_h))
    canvas.save(path)
    for image in rendered:
        image.close()
    return path


def figure1(ctx: BuildContext) -> None:
    primary = ctx.data.primary().copy()
    order = ["Baseline", "Placebo", "Psychedelic", "Between", "After"]
    fig = plt.figure(figsize=(FULL_WIDTH, 5.25))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1.05, 1], hspace=0.42, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a")
    title(ax, "Precision longitudinal sampling")
    maximums = primary.groupby(["SubjectID", "Condition"]).size().groupby("Condition").max()
    starts: dict[str, float] = {}
    cursor = 0.0
    for condition in order:
        starts[condition] = cursor
        cursor += maximums.get(condition, 1) * 0.72 + 1.8
    x_ticks = []
    x_labels = []
    for row, subject in enumerate(sorted(primary.SubjectID.unique(), key=lambda x: int(x.split("-")[-1]))):
        subject_data = primary[primary.SubjectID == subject]
        for condition in order:
            files = subject_data.loc[subject_data.Condition == condition, "FileKey"].sort_values().tolist()
            xs = starts[condition] + np.arange(len(files)) * 0.72
            ax.scatter(xs, np.full(len(xs), row), s=13, color=COLORS[condition], marker="s", edgecolor="white", linewidth=0.25)
    for condition in order:
        subset = primary[primary.Condition == condition]
        maximum = subset.groupby("SubjectID").size().max()
        center = starts[condition] + max(maximum - 1, 0) * 0.36
        x_ticks.append(center)
        x_labels.append("MPH\ncontrol" if condition == "Placebo" else DISPLAY_CONDITION[condition])
    ax.set_yticks(range(7), [f"P{i}" for i in range(1, 8)])
    ax.set_xticks(x_ticks, x_labels)
    ax.set_ylim(6.6, -0.6)
    ax.set_xlabel("Retained scanning sessions (n = 101)")
    clean_axis(ax)

    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b")
    title(ax, "Matched analyses across spatial scales")
    ax.axis("off")
    boxes = [
        (0.36, 0.78, 0.28, 0.15, "Cortical BOLD"),
        (0.04, 0.43, 0.27, 0.18, "Vertex scale\nNGSC · CHARM"),
        (0.365, 0.43, 0.27, 0.18, "ROI scale\nNGSC · CHARM"),
        (0.69, 0.43, 0.27, 0.18, "Network geometry\nProcrustes"),
        (0.365, 0.09, 0.27, 0.18, "State dynamics\nLEiDA"),
    ]
    for x, y, w, h, text in boxes:
        patch = plt.Rectangle((x, y), w, h, facecolor="#F4F4F4", edgecolor="#555555", linewidth=0.7, transform=ax.transAxes)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", transform=ax.transAxes, fontsize=6.6)
    arrows = [((0.45, 0.78), (0.20, 0.61)), ((0.50, 0.78), (0.50, 0.61)), ((0.55, 0.78), (0.80, 0.61)), ((0.50, 0.43), (0.50, 0.27))]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, xycoords="axes fraction", arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "#555555"})

    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "c")
    title(ax, "Competing predictions")
    ax.axis("off")
    ax.text(0.02, 0.79, "Entropic expansion", transform=ax.transAxes, fontweight="bold", fontsize=6.5)
    ax.text(0.53, 0.79, "Scale-dependent reorganization", transform=ax.transAxes, fontweight="bold", fontsize=6.5)
    predictions = [
        ("Higher dimensionality", "Lower global dimensionality"),
        ("Faster, variable transitions", "Slower global kinetics"),
        ("Greater complexity at all scales", "Local increase; macroscale decrease"),
    ]
    for row, (left_text, right_text) in enumerate(predictions):
        y = 0.59 - row * 0.22
        ax.text(0.02, y, left_text, transform=ax.transAxes, fontsize=6.2, va="center")
        ax.text(0.53, y, right_text, transform=ax.transAxes, fontsize=6.2, va="center")
        ax.plot([0, 1], [y - 0.11, y - 0.11], transform=ax.transAxes, color="#D0D0D0", lw=0.45)
    ax.plot([0.5, 0.5], [0.05, 0.86], transform=ax.transAxes, color="#D0D0D0", lw=0.45)

    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "d")
    title(ax, "Observed acute phenotype")
    labels = ["Local spatial\ncomplexity", "Macroscale spatial\ncomplexity", "Manifold\ndimensionality", "State transition\nrate"]
    directions = [1, -1, -1, -1]
    colors = [COLORS["After"], COLORS["Placebo"], COLORS["Psychedelic"], "#333333"]
    y = np.arange(4)[::-1]
    for yi, direction, color in zip(y, directions, colors):
        ax.arrow(0, yi, 0.72 * direction, 0, width=0.025, head_width=0.18, head_length=0.12, length_includes_head=True, color=color)
    ax.axvline(0, color="#A0A0A0", lw=0.6)
    ax.set_xlim(-1, 1)
    ax.set_yticks(y, labels)
    ax.set_xticks([-0.7, 0.7], ["Decrease", "Increase"])
    clean_axis(ax)

    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.09, top=0.95)

    export_figure(fig, ctx.fig_dir, 1)
    plt.close(fig)
    counts = primary.groupby(["SubjectID", "Condition"], as_index=False).size().rename(columns={"size": "Scans"})
    ctx.save_source(1, [("a", counts)])
    ctx.save_stats(1, [])


def figure2(ctx: BuildContext) -> None:
    primary = ctx.data.primary()
    vertex = ctx.data.vertex_charm()
    topology = ctx.data.topology()
    stats_rows: list[dict[str, object]] = []
    sources: list[tuple[str, pd.DataFrame]] = []
    fig = plt.figure(figsize=(FULL_WIDTH, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.08], hspace=0.5, wspace=0.62)

    inner = gs[0, 0].subgridspec(1, 2, wspace=0.9)
    ax1 = fig.add_subplot(inner[0, 0])
    ax2 = fig.add_subplot(inner[0, 1])
    panel_label(ax1, "a", x=-0.35)
    title(ax1, "Manifold dimensionality")
    sources.append(("a_roi", paired_plot(ax1, primary, "QED", "ROI CHARM\ndimensionality")))
    sources.append(("a_vertex", paired_plot(ax2, vertex, "QED", "Vertex CHARM\ndimensionality")))

    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b")
    title(ax, "Scale × condition interaction")
    interaction_rows = []
    for scale, value in [("ROI", "NGSC"), ("Vertex", "NGSC_vtx")]:
        for condition in ["Placebo", "Psychedelic"]:
            frame = primary[primary.Condition == condition].groupby("SubjectID", as_index=False)[value].mean()
            mean = frame[value].mean()
            sem = frame[value].sem()
            interaction_rows.append({"Scale": scale, "Condition": condition, "Mean": mean, "CI": 1.96 * sem})
    interaction = pd.DataFrame(interaction_rows)
    for scale, marker in [("ROI", "o"), ("Vertex", "s")]:
        frame = interaction[interaction.Scale == scale]
        x = np.arange(2)
        ax.errorbar(x, frame.Mean, yerr=frame.CI, marker=marker, markersize=4.2, capsize=2, label=scale, color="#222222" if scale == "ROI" else COLORS["After"], linestyle="-" if scale == "ROI" else "--")
    ax.set_xticks([0, 1], ["Active\ncontrol", "Psilocybin"])
    ax.set_ylabel("Normalized global spatial complexity")
    ax.legend(title="Scale")
    clean_axis(ax)
    sources.append(("b", interaction))
    wide_roi = primary[primary.Condition.isin(["Placebo", "Psychedelic"])].pivot(index="SubjectID", columns="Condition", values="NGSC")
    wide_vtx = primary[primary.Condition.isin(["Placebo", "Psychedelic"])].pivot(index="SubjectID", columns="Condition", values="NGSC_vtx")
    did = (wide_vtx.Psychedelic - wide_vtx.Placebo) - (wide_roi.Psychedelic - wide_roi.Placebo)
    t_did, p_did = stats.ttest_1samp(did, 0)
    stats_rows.append({"metric": "NGSC scale x condition", "contrast": "vertex delta - ROI delta", "estimate": did.mean(), "ci_low": np.quantile([ctx.rng.choice(did, len(did)).mean() for _ in range(5000)], 0.025), "ci_high": np.quantile([ctx.rng.choice(did, len(did)).mean() for _ in range(5000)], 0.975), "t": t_did, "df": 6, "p": p_did, "effect_dz": did.mean() / did.std(ddof=1), "n": 7})

    ax = fig.add_subplot(gs[0, 2])
    panel_label(ax, "c")
    title(ax, "Standardized core effects")
    effect_rows = []
    core_stats = []
    for data, value, label in [(primary, "QED", "ROI CHARM"), (vertex, "QED", "Vertex CHARM"), (primary, "NGSC", "ROI NGSC"), (primary, "NGSC_vtx", "Vertex NGSC")]:
        result, paired = paired_contrast(data, value, "Psychedelic", "Placebo", ctx.rng, label)
        scale = paired.Difference.std(ddof=1)
        effect_rows.append({"metric": label, "estimate": result.effect_dz, "ci_low": result.ci_low / scale, "ci_high": result.ci_high / scale, "p": result.p})
        core_stats.append(result.row())
    effects = pd.DataFrame(effect_rows)
    effects["q_core"] = bh_fdr(effects.p)
    for row, q_value in zip(core_stats, effects.q_core):
        row["q_core"] = q_value
    stats_rows.extend(core_stats)
    forest(ax, effects, xlabel="Standardized paired change")
    sources.append(("c", effects))

    ax = fig.add_subplot(gs[1, 0:2])
    panel_label(ax, "d", x=-0.06)
    title(ax, "Descriptive vertex-level effect map")
    left, right = _surface_array(ctx.data.vertex_map())
    asset = render_surface_asset(left, right, ctx.cache_dir / "vertex_ngsc_effect.png", views=4)
    ax.imshow(Image.open(asset))
    ax.axis("off")
    map_values = np.concatenate([left[np.isfinite(left)], right[np.isfinite(right)]])
    sources.append(("d", pd.DataFrame({"VertexEffect": map_values})))

    ax = fig.add_subplot(gs[1, 2])
    panel_label(ax, "e")
    title(ax, "Connectivity corroboration")
    topo = topology.copy()
    topo["FC_separation"] = topo.FC_within - topo.FC_between
    fc_rows = []
    for value, label in [("FC_within", "Within-network FC"), ("FC_between", "Between-network FC"), ("FC_separation", "Within − between")]:
        result, paired = paired_contrast(topo, value, "Psychedelic", "Placebo", ctx.rng, label)
        fc_rows.append({"metric": label, "estimate": result.estimate, "ci_low": result.ci_low, "ci_high": result.ci_high})
        stats_rows.append(result.row())
        paired["Metric"] = label
        sources.append(("e", paired))
    forest(ax, pd.DataFrame(fc_rows), xlabel="Psilocybin − control (r)")

    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.07, top=0.95)
    export_figure(fig, ctx.fig_dir, 2)
    plt.close(fig)
    ctx.save_source(2, sources)
    ctx.save_stats(2, stats_rows)


def figure3(ctx: BuildContext) -> None:
    global_data = ctx.data.network_global()
    pair_data = ctx.data.network_pairs()
    stats_rows: list[dict[str, object]] = []
    sources: list[tuple[str, pd.DataFrame]] = []
    fig = plt.figure(figsize=(FULL_WIDTH, 6.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.9, 1.1], hspace=0.5, wspace=0.6)

    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a")
    title(ax, "Geometric distance metrics")
    ax.axis("off")
    center = plt.Circle((0.5, 0.52), 0.11, color="#E6E6E6", ec="#555555", transform=ax.transAxes)
    ax.add_patch(center)
    ax.text(0.5, 0.52, "Global\nmanifold", ha="center", va="center", transform=ax.transAxes, fontsize=6.5)
    for angle, label in zip(np.linspace(0, 2 * np.pi, 5)[:-1], ["DMN", "VIS", "AUD", "SM"]):
        x, y = 0.5 + 0.34 * np.cos(angle), 0.52 + 0.34 * np.sin(angle)
        circle = plt.Circle((x, y), 0.075, color="white", ec=COLORS["Psychedelic"], transform=ax.transAxes)
        ax.add_patch(circle)
        ax.text(x, y, label, ha="center", va="center", transform=ax.transAxes, fontsize=6)
        ax.plot([0.5, x], [0.52, y], color="#888888", lw=0.65, transform=ax.transAxes)
    ax.text(0.04, 0.05, "Radial: network-to-global\nPairwise: inter-network", transform=ax.transAxes, fontsize=6.3)

    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b")
    title(ax, "Network-to-global effects")
    network_rows = []
    for network in NETWORKS:
        result, paired = paired_contrast(global_data[global_data.Network == network], "NetToGlobalDist", "Psychedelic", "Placebo", ctx.rng, network)
        network_rows.append({"network": NETWORK_LABELS[network], "estimate": result.estimate, "ci_low": result.ci_low, "ci_high": result.ci_high})
        stats_rows.append(result.row())
        paired["Network"] = network
        sources.append(("b", paired))
    network_effects = pd.DataFrame(network_rows).sort_values("estimate")
    forest(ax, network_effects, label_col="network", xlabel="Psilocybin − control distance")

    ax = fig.add_subplot(gs[0, 2])
    panel_label(ax, "c")
    title(ax, "Exploratory pairwise effects")
    pair_rows = []
    for pair in sorted(pair_data.Pair.unique()):
        result, _ = paired_contrast(pair_data[pair_data.Pair == pair], "Procrustes", "Psychedelic", "Placebo", ctx.rng, pair)
        pair_rows.append({"Pair": pair, **result.row()})
    pair_effects = pd.DataFrame(pair_rows)
    pair_effects["q"] = bh_fdr(pair_effects.p)
    matrix = np.full((8, 8), np.nan)
    for _, row in pair_effects.iterrows():
        first, second = row.Pair.split("-")
        i, j = NETWORKS.index(first), NETWORKS.index(second)
        matrix[i, j] = matrix[j, i] = row.estimate
    bound = np.nanquantile(np.abs(matrix), 0.98)
    sns.heatmap(matrix, mask=np.triu(np.ones_like(matrix, dtype=bool)), cmap="RdBu_r", center=0, vmin=-bound, vmax=bound, xticklabels=NETWORKS, yticklabels=NETWORKS, square=True, linewidths=0.35, cbar_kws={"label": "Δ distance", "shrink": 0.72, "orientation": "horizontal", "pad": 0.1}, ax=ax)
    for _, row in pair_effects.iterrows():
        first, second = row.Pair.split("-")
        i, j = NETWORKS.index(first), NETWORKS.index(second)
        x, y = max(i, j) + 0.5, min(i, j) + 0.5
        if row.q < 0.05:
            ax.scatter(x, y, s=12, marker="o", color="black")
        elif row.p < 0.05:
            ax.scatter(x, y, s=13, marker="o", facecolor="none", edgecolor="black", linewidth=0.65)
    stats_rows.extend(pair_effects.to_dict("records"))
    sources.append(("c", pair_effects))

    ax = fig.add_subplot(gs[1, 0:2])
    panel_label(ax, "d", x=-0.06)
    title(ax, "Aligned network projection")
    mean_matrices = {}
    for condition in ["Placebo", "Psychedelic"]:
        frame = pair_data[pair_data.Condition == condition].groupby("Pair").Procrustes.mean()
        matrix_condition = np.zeros((8, 8))
        for pair, value in frame.items():
            first, second = pair.split("-")
            i, j = NETWORKS.index(first), NETWORKS.index(second)
            matrix_condition[i, j] = matrix_condition[j, i] = value
        mean_matrices[condition] = matrix_condition
    models = {
        condition: MDS(n_components=2, dissimilarity="precomputed", random_state=ctx.seed, normalized_stress="auto", n_init=8)
        for condition in ["Placebo", "Psychedelic"]
    }
    control = models["Placebo"].fit_transform(mean_matrices["Placebo"])
    drug_raw = models["Psychedelic"].fit_transform(mean_matrices["Psychedelic"])
    control = control - control.mean(axis=0)
    drug_raw = drug_raw - drug_raw.mean(axis=0)
    rotation, _ = orthogonal_procrustes(drug_raw, control)
    drug = drug_raw @ rotation
    for index, network in enumerate(NETWORKS):
        ax.annotate("", xy=drug[index], xytext=control[index], arrowprops={"arrowstyle": "->", "lw": 0.6, "color": "#8A8A8A"})
        ax.text(drug[index, 0], drug[index, 1], f"  {network}", fontsize=5.7, va="center")
    for condition, coords, color in [("Placebo", control, COLORS["Placebo"]), ("Psychedelic", drug, COLORS["Psychedelic"])]:
        ax.scatter(coords[:, 0], coords[:, 1], s=23, color=color, edgecolor="white", linewidth=0.35, label=DISPLAY_CONDITION[condition].replace("\n", " "))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="lower right")
    ax.text(0.01, 0.01, f"MDS stress: {models['Placebo'].stress_:.3f} / {models['Psychedelic'].stress_:.3f}", transform=ax.transAxes, fontsize=5.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    sources.append(("d", pd.concat([
        pd.DataFrame({"Network": NETWORKS, "Condition": "Placebo", "MDS1": control[:, 0], "MDS2": control[:, 1]}),
        pd.DataFrame({"Network": NETWORKS, "Condition": "Psychedelic", "MDS1": drug[:, 0], "MDS2": drug[:, 1]}),
    ], ignore_index=True)))

    ax = fig.add_subplot(gs[1, 2])
    panel_label(ax, "e")
    title(ax, "Participant consistency")
    participant = global_data[global_data.Condition.isin(["Placebo", "Psychedelic"])].groupby(["SubjectID", "Condition"], as_index=False).NetToGlobalDist.mean()
    sources.append(("e", paired_plot(ax, participant, "NetToGlobalDist", "Mean network-to-global distance")))
    result, _ = paired_contrast(participant, "NetToGlobalDist", "Psychedelic", "Placebo", ctx.rng, "Mean network-to-global")
    stats_rows.append(result.row())

    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.07, top=0.95)
    export_figure(fig, ctx.fig_dir, 3)
    plt.close(fig)
    ctx.save_source(3, sources)
    ctx.save_stats(3, stats_rows)


def figure4(ctx: BuildContext, leida_metrics: pd.DataFrame, transitions: pd.DataFrame) -> None:
    dynamics = leida_metrics[
        (leida_metrics.Cohort == "Psilocybin") & leida_metrics.Condition.isin(["Placebo", "Psychedelic"])
    ].copy()
    state_network = ctx.data.state_network()
    centroids = ctx.data.state_centroids()
    stats_rows: list[dict[str, object]] = []
    sources: list[tuple[str, pd.DataFrame]] = []
    fig = plt.figure(figsize=(FULL_WIDTH, 7.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.92, 1.08], hspace=0.52, wspace=0.68)

    inner = gs[0, 0].subgridspec(1, 2, wspace=0.9)
    ax1 = fig.add_subplot(inner[0, 0])
    ax2 = fig.add_subplot(inner[0, 1])
    panel_label(ax1, "a", x=-0.35)
    title(ax1, "State kinetics")
    sources.append(("a_switch", paired_plot(ax1, dynamics, "SwitchRate", "Transition rate")))
    sources.append(("a_entropy", paired_plot(ax2, dynamics, "Entropy", "Occupancy entropy (bits)")))
    for value, label in [("SwitchRate", "Transition rate"), ("Entropy", "Occupancy entropy")]:
        result, _ = paired_contrast(dynamics, value, "Psychedelic", "Placebo", ctx.rng, label)
        stats_rows.append(result.row())

    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b")
    title(ax, "Transition-matrix change")
    transition_psilo = transitions[(transitions.Cohort == "Psilocybin") & transitions.Condition.isin(["Placebo", "Psychedelic"])]
    matrices = {}
    for condition in ["Placebo", "Psychedelic"]:
        matrices[condition] = transition_psilo[transition_psilo.Condition == condition].pivot_table(index="FromState", columns="ToState", values="Probability", aggfunc="mean").reindex(index=range(1, 7), columns=range(1, 7)).to_numpy()
    difference = matrices["Psychedelic"] - matrices["Placebo"]
    bound = np.nanquantile(np.abs(difference), 0.98)
    sns.heatmap(difference, cmap="RdBu_r", center=0, vmin=-bound, vmax=bound, square=True, linewidths=0.35, xticklabels=range(1, 7), yticklabels=range(1, 7), cbar_kws={"label": "Δ probability", "shrink": 0.58, "pad": 0.02}, ax=ax)
    ax.set_xlabel("To state")
    ax.set_ylabel("From state")
    sources.append(("b", transition_psilo))

    ax = fig.add_subplot(gs[0, 2])
    panel_label(ax, "c")
    title(ax, "State occupancy effects")
    occupancy_rows = []
    for state in range(1, 7):
        value = f"State{state}_Occupancy"
        result, paired = paired_contrast(dynamics, value, "Psychedelic", "Placebo", ctx.rng, f"State {state}")
        occupancy_rows.append(result.row())
        paired["State"] = state
        sources.append(("c", paired))
    occupancy = pd.DataFrame(occupancy_rows)
    occupancy["q"] = bh_fdr(occupancy.p)
    stats_rows.extend(occupancy.to_dict("records"))
    forest(ax, occupancy, xlabel="Psilocybin − control occupancy")

    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "d")
    title(ax, "State-network composition")
    pbo = state_network[state_network.Condition == "Placebo"].pivot(index="StateID", columns="Network", values="mean_Correlation")
    psy = state_network[state_network.Condition == "Psychedelic"].pivot(index="StateID", columns="Network", values="mean_Correlation")
    delta = psy - pbo
    bound = np.nanquantile(np.abs(delta.to_numpy()), 0.98)
    abbreviations = {
        "auditory": "AUD", "cinguloopercular": "CO", "cinguloparietal": "CP", "default": "DMN",
        "dorsalAttention": "DA", "frontoparietal": "FP", "none": "None", "retrosplenialTemporal": "RT",
        "salience": "SAL", "somatomotorHand": "SM-H", "somatomotorMouth": "SM-M",
        "ventralAttention": "VA", "visual": "VIS",
    }
    sns.heatmap(delta, cmap="RdBu_r", center=0, vmin=-bound, vmax=bound, linewidths=0.35, xticklabels=[abbreviations.get(x, x) for x in delta.columns], cbar_kws={"label": "Δ correlation", "shrink": 0.62, "pad": 0.02}, ax=ax)
    ax.set_xlabel("Network")
    ax.set_ylabel("State")
    ax.tick_params(axis="x", rotation=90, labelsize=5.4)
    sources.append(("d", delta.reset_index()))

    ax = fig.add_subplot(gs[1, 1:3])
    panel_label(ax, "e", x=-0.06)
    title(ax, "Representative cortical state motifs")
    roi_cols = [column for column in centroids.columns if column.startswith("ROI_")]
    state_frames = []
    assets = []
    for state in [1, 4, 6]:
        values = centroids[(centroids.Condition == "Psychedelic") & (centroids.StateID == state)][roi_cols].mean().to_numpy(float)
        left, right = _parcel_surface(values)
        assets.append(render_surface_asset(left, right, ctx.cache_dir / f"state_{state}_surface.png", views=2))
        state_frames.append(pd.DataFrame({"State": state, "ROI": np.arange(1, len(values) + 1), "Centroid": values}))
    canvas = Image.new("RGBA", (1800, 600), "white")
    for index, asset in enumerate(assets):
        image = Image.open(asset).convert("RGBA")
        image.thumbnail((560, 520))
        canvas.alpha_composite(image, (index * 600 + 20, 50))
    composed = ctx.cache_dir / "selected_state_surfaces.png"
    canvas.save(composed)
    ax.imshow(canvas)
    ax.axis("off")
    for index, state in enumerate([1, 4, 6]):
        ax.text((index + 0.5) / 3, 0.98, f"State {state}", transform=ax.transAxes, ha="center", va="top", fontsize=7, fontweight="bold")
    sources.append(("e", pd.concat(state_frames, ignore_index=True)))

    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.08, top=0.95)
    export_figure(fig, ctx.fig_dir, 4)
    plt.close(fig)
    ctx.save_source(4, sources)
    ctx.save_stats(4, stats_rows)


def figure4_kinetics(ctx: BuildContext) -> None:
    """Psilocybin state kinetics only (per-scan LEiDA, as in Tables S1/S3/S4)."""
    leida = load_perscan_leida(ctx.root)
    dynamics = leida[(leida.Cohort == "Psilocybin") & leida.Condition.isin(["Placebo", "Psychedelic"])]
    stats_rows: list[dict[str, object]] = []
    sources: list[tuple[str, pd.DataFrame]] = []
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH * 0.85, 2.8))
    for ax, letter, value, label in [(axes[0], "a", "SwitchRate", "Transition rate"), (axes[1], "b", "Entropy", "Occupancy entropy (bits)")]:
        panel_label(ax, letter, x=-0.3)
        sources.append((letter, paired_plot(ax, dynamics, value, label)))
        result, _ = paired_contrast(dynamics, value, "Psychedelic", "Placebo", ctx.rng, label)
        stats_rows.append(result.row())
        ax.set_title(format_p(result.p), fontsize=6.5)
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.14, top=0.88, wspace=0.45)
    export_figure(fig, ctx.fig_dir, 4)
    plt.close(fig)
    ctx.save_source(4, sources)
    ctx.save_stats(4, stats_rows)


def figure5(ctx: BuildContext) -> None:
    primary = ctx.data.primary()
    vertex = ctx.data.vertex_charm()
    topology = ctx.data.topology()
    dynamics = ctx.data.dynamics()
    global_data = ctx.data.network_global()
    pairs = ctx.data.network_pairs()
    stats_rows: list[dict[str, object]] = []
    sources: list[tuple[str, pd.DataFrame]] = []
    fig = plt.figure(figsize=(FULL_WIDTH, 7.1))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.95], hspace=0.55, wspace=0.65)

    metric_specs = [
        (primary, "QED", "ROI CHARM"),
        (vertex, "QED", "Vertex CHARM"),
        (primary, "NGSC_vtx", "Vertex NGSC"),
        (primary, "NGSC", "ROI NGSC"),
        (dynamics, "SwitchRate", "Transition rate"),
        (dynamics, "Entropy", "Occupancy entropy"),
        (topology, "FC_within", "Within-network FC"),
        (topology, "FC_between", "Between-network FC"),
        (global_data, "NetToGlobalDist", "Network-to-global"),
        (pairs, "Procrustes", "Inter-network distance"),
    ]
    recovery_rows = []
    for data, value, label in metric_specs:
        for contrast_label, a, b in [("Acute", "Psychedelic", "Placebo"), ("Three-week", "After", "Baseline")]:
            result, paired = paired_contrast(data, value, a, b, ctx.rng, label)
            scale = paired.Difference.std(ddof=1)
            recovery_rows.append({"metric": label, "contrast_type": contrast_label, "estimate": result.estimate / scale, "ci_low": result.ci_low / scale, "ci_high": result.ci_high / scale})
            stats_rows.append({**result.row(), "contrast_type": contrast_label})
            paired["Metric"] = label
            paired["ContrastType"] = contrast_label
            sources.append(("a", paired))
    recovery = pd.DataFrame(recovery_rows)
    sources.append(("a_summary", recovery))
    ax = fig.add_subplot(gs[0, 0:2])
    panel_label(ax, "a", x=-0.06)
    title(ax, "Acute and three-week effects")
    y_base = np.arange(len(metric_specs))[::-1]
    ax.axvline(0, color="#888888", lw=0.65)
    for offset, contrast_type, color in [(-0.13, "Acute", COLORS["Psychedelic"]), (0.13, "Three-week", COLORS["After"])]:
        frame = recovery[recovery.contrast_type == contrast_type].set_index("metric").loc[[x[2] for x in metric_specs]].reset_index()
        for y, (_, row) in zip(y_base + offset, frame.iterrows()):
            ax.plot([row.ci_low, row.ci_high], [y, y], color=color, lw=1.1)
            ax.scatter(row.estimate, y, color=color, s=18, edgecolor="white", linewidth=0.3, label=contrast_type if y == y_base[0] + offset else None)
    ax.set_yticks(y_base, [x[2] for x in metric_specs])
    ax.set_xlabel("Standardized within-participant change")
    ax.legend(loc="lower right")
    clean_axis(ax, grid=True)

    ax = fig.add_subplot(gs[0, 2])
    panel_label(ax, "b")
    title(ax, "Network follow-up effects")
    rows = []
    for network in NETWORKS:
        result, paired = paired_contrast(global_data[global_data.Network == network], "NetToGlobalDist", "After", "Baseline", ctx.rng, network)
        rows.append({"network": NETWORK_LABELS[network], "estimate": result.estimate * 1e3, "ci_low": result.ci_low * 1e3, "ci_high": result.ci_high * 1e3})
        stats_rows.append(result.row())
        paired["Network"] = network
        sources.append(("b", paired))
    forest(ax, pd.DataFrame(rows).sort_values("estimate"), label_col="network", xlabel="Follow-up − baseline (×10⁻³)")

    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "c")
    title(ax, "Inter-network follow-up effects")
    pair_rows = []
    for pair in sorted(pairs.Pair.unique()):
        result, _ = paired_contrast(pairs[pairs.Pair == pair], "Procrustes", "After", "Baseline", ctx.rng, pair)
        pair_rows.append({"Pair": pair, **result.row()})
    pair_effects = pd.DataFrame(pair_rows)
    pair_effects["q"] = bh_fdr(pair_effects.p)
    matrix = np.full((8, 8), np.nan)
    for _, row in pair_effects.iterrows():
        first, second = row.Pair.split("-")
        i, j = NETWORKS.index(first), NETWORKS.index(second)
        matrix[i, j] = matrix[j, i] = row.estimate
    bound = np.nanquantile(np.abs(matrix), 0.98)
    sns.heatmap(matrix, mask=np.triu(np.ones_like(matrix, dtype=bool)), cmap="RdBu_r", center=0, vmin=-bound, vmax=bound, square=True, linewidths=0.35, xticklabels=NETWORKS, yticklabels=NETWORKS, cbar_kws={"label": "Δ distance", "shrink": 0.72, "orientation": "horizontal", "pad": 0.1}, ax=ax)
    stats_rows.extend(pair_effects.to_dict("records"))
    sources.append(("c", pair_effects))

    inner = gs[1, 1:3].subgridspec(1, 2, wspace=0.42)
    for index, (data, value, label) in enumerate([(global_data, "NetToGlobalDist", "Mean network-to-global distance"), (pairs, "Procrustes", "Mean inter-network distance")]):
        ax = fig.add_subplot(inner[0, index])
        if index == 0:
            panel_label(ax, "d", x=-0.16)
            title(ax, "Longitudinal trajectories")
        participant = data.groupby(["SubjectID", "Condition"], as_index=False)[value].mean()
        order = ["Baseline", "Placebo", "Psychedelic", "After"]
        for subject, frame in participant.groupby("SubjectID"):
            frame = frame.set_index("Condition").reindex(order)
            ax.plot(range(4), frame[value], color="#A5A5A5", lw=0.65, marker="o", markersize=2.5)
        means = participant.groupby("Condition")[value].mean().reindex(order)
        ax.plot(range(4), means, color="#222222", lw=1.3, marker="o", markersize=4)
        labels = ["Baseline", "Active\ncontrol", "Psilocybin", "Three-week\nfollow-up"]
        ax.set_xticks(range(4), labels, rotation=25, ha="right")
        ax.set_ylabel(label)
        clean_axis(ax)
        sources.append(("d", participant.assign(Metric=label)))

    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.12, top=0.95)
    export_figure(fig, ctx.fig_dir, 5)
    plt.close(fig)
    ctx.save_source(5, sources)
    ctx.save_stats(5, stats_rows)


def format_p(p: float) -> str:
    """Paired-test p value for on-figure annotation."""
    if not np.isfinite(p):
        return ""
    if p >= 0.001:
        return f"p = {p:.3f}"
    mantissa, exponent = f"{p:.1e}".split("e")
    return f"p = {mantissa}×10$^{{{int(exponent)}}}$"


def load_perscan_leida(root: Path) -> pd.DataFrame:
    """Per-scan LEiDA kinetics from the MATLAB pipelines (source of Tables S1/S3/S4)."""
    frames = []
    psilo = pd.read_csv(root / "BL_code/outputs/csv_exports/DynTbl.csv")
    frames.append(psilo.assign(Cohort="Psilocybin"))
    for cohort, path, prefix in [("DMT", "BL_code/outputs_DMT/MetricsTbl.csv", "S"), ("LSD", "BL_code/outputs_LSD/MetricsTbl.csv", "sub-")]:
        frame = pd.read_csv(root / path)
        frame["SubjectID"] = frame.SubjectID.str.replace(prefix, f"{cohort}-", regex=False)
        frame["Condition"] = frame.Condition.replace({"Psychedelic": cohort})
        frames.append(frame.assign(Cohort=cohort))
    out = pd.concat(frames, ignore_index=True)[["Cohort", "SubjectID", "Condition", "SwitchRate", "Entropy"]]
    return out.dropna().groupby(["Cohort", "SubjectID", "Condition"], as_index=False).mean()


def figure6(ctx: BuildContext, leida_metrics: pd.DataFrame) -> None:
    cross = ctx.data.cross_drug()
    # Dimensionality from the BL_Procrustes_analysis_{DMT,LSD}.m pipelines (fixed QDM bandwidth across
    # conditions, as for psilocybin and the GSR analysis); the cross-drug .mat files tuned epsilon per condition.
    for cohort, path, prefix in [("DMT", "BL_code/outputs_DMT/MetricsTbl.csv", "S"), ("LSD", "BL_code/outputs_LSD/MetricsTbl.csv", "sub-")]:
        qed = pd.read_csv(ctx.root / path).dropna(subset=["QED"]).groupby(["SubjectID", "Condition"], as_index=False).QED.first()
        qed["SubjectID"] = qed.SubjectID.str.replace(prefix, f"{cohort}-", regex=False)
        qed["Condition"] = qed.Condition.replace({"Psychedelic": cohort})
        lookup = qed.set_index(["SubjectID", "Condition"]).QED
        rows = cross.Cohort == cohort
        cross.loc[rows, "Dimensionality"] = [lookup.get((sid, cond), np.nan) for sid, cond in zip(cross.loc[rows, "SubjectID"], cross.loc[rows, "Condition"])]
    primary = ctx.data.primary()
    sources: list[tuple[str, pd.DataFrame]] = []
    stats_rows: list[dict[str, object]] = []

    psilo = primary[["SubjectID", "Condition", "QED", "NGSC"]].rename(columns={"QED": "Dimensionality", "NGSC": "ROI_NGSC"})
    psilo = psilo[psilo.Condition.isin(["Placebo", "Psychedelic"])].copy()
    psilo["Cohort"] = "Psilocybin"
    psilo["Condition"] = psilo.Condition.replace({"Psychedelic": "Psilocybin"})
    dyn_psilo = leida_metrics[
        (leida_metrics.Cohort == "Psilocybin") & leida_metrics.Condition.isin(["Placebo", "Psychedelic"])
    ][["SubjectID", "Condition", "SwitchRate", "Entropy"]].copy()
    dyn_psilo["Condition"] = dyn_psilo.Condition.replace({"Psychedelic": "Psilocybin"})
    psilo = psilo.merge(dyn_psilo, on=["SubjectID", "Condition"], how="left")

    validation = cross.rename(columns={"ClusterEntropy": "Entropy"}).copy()
    validation = validation.merge(
        leida_metrics[leida_metrics.Cohort.isin(["DMT", "LSD"])][["Cohort", "SubjectID", "Condition", "SwitchRate", "Entropy"]],
        on=["Cohort", "SubjectID", "Condition"],
        how="left",
        suffixes=("_cluster", ""),
    )
    all_data = pd.concat([psilo, validation], ignore_index=True, sort=False)
    sources.append(("all", all_data))

    fig = plt.figure(figsize=(FULL_WIDTH, 7.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.9, 1.1], hspace=0.5)
    top_grid = outer[0].subgridspec(1, 2, width_ratios=[0.85, 2.15], wspace=0.55)
    bottom_grid = outer[1].subgridspec(1, 3, width_ratios=[0.95, 1.0, 1.08], wspace=0.78)
    ax = fig.add_subplot(top_grid[0, 0])
    panel_label(ax, "a")
    title(ax, "Validation cohort designs")
    ax.axis("off")
    cohort_table = pd.DataFrame(
        [
            ["Psilocybin", "7", "Repeated", "Gordon 333"],
            ["DMT", "20", "Paired acute", "AAL 112"],
            ["LSD", "15", "Paired acute", "Gordon 333"],
        ],
        columns=["Cohort", "n", "Design", "Parcellation"],
    )
    display_table = cohort_table.rename(columns={"Parcellation": "Atlas"}).copy()
    display_table["Cohort"] = display_table.Cohort.replace({"Psilocybin": "Psilo."})
    display_table["Design"] = display_table.Design.replace({"Paired acute": "Paired"})
    table = ax.table(cellText=display_table.values, colLabels=display_table.columns, cellLoc="left", colLoc="left", colWidths=[0.24, 0.09, 0.33, 0.38], bbox=[0, 0.12, 1.06, 0.72])
    table.auto_set_font_size(False)
    table.set_fontsize(5.0)
    for (r, _), cell in table.get_celld().items():
        cell.set_linewidth(0.4)
        cell.set_edgecolor("#D0D0D0")
        cell.set_facecolor("#F4F4F4" if r == 0 else "white")
    sources.append(("a", cohort_table))

    metric_specs = [("Dimensionality", "Manifold dimensionality"), ("SwitchRate", "Transition rate"), ("Entropy", "Occupancy entropy"), ("ROI_NGSC", "ROI NGSC")]
    effects = []
    paired_sources = []
    condition_map = {"Psilocybin": ("Psilocybin", "Placebo"), "DMT": ("DMT", "Placebo"), "LSD": ("LSD", "Placebo")}
    for cohort in ["Psilocybin", "DMT", "LSD"]:
        frame = all_data[all_data.Cohort == cohort]
        drug, control = condition_map[cohort]
        for value, label in metric_specs:
            result, paired = standardized_within_study(frame, value, drug, control, ctx.rng, label)
            effects.append({"Cohort": cohort, "metric": label, "estimate": result.estimate, "ci_low": result.ci_low, "ci_high": result.ci_high, "p": result.p, "effect_dz": result.effect_dz, "n": result.n})
            stats_rows.append({**result.row(), "Cohort": cohort})
            paired["Cohort"] = cohort
            paired["Metric"] = label
            paired_sources.append(paired)
    effects_frame = pd.DataFrame(effects)
    sources.append(("b", pd.concat(paired_sources, ignore_index=True, sort=False)))

    ax = fig.add_subplot(top_grid[0, 1])
    panel_label(ax, "b", x=-0.07)
    title(ax, "Standardized effects across cohorts")
    y_metrics = np.arange(4)[::-1]
    offsets = {"Psilocybin": -0.18, "DMT": 0.0, "LSD": 0.18}
    ax.axvline(0, color="#888888", lw=0.65)
    for cohort in ["Psilocybin", "DMT", "LSD"]:
        frame = effects_frame[effects_frame.Cohort == cohort].set_index("metric").loc[[x[1] for x in metric_specs]].reset_index()
        for y, (_, row) in zip(y_metrics + offsets[cohort], frame.iterrows()):
            ax.plot([row.ci_low, row.ci_high], [y, y], color=COLORS[cohort], lw=1.1)
            ax.scatter(row.estimate, y, color=COLORS[cohort], s=20, edgecolor="white", linewidth=0.3, label=cohort if y == y_metrics[0] + offsets[cohort] else None)
            ax.text(1.02, y, format_p(row.p), transform=ax.get_yaxis_transform(), color=COLORS[cohort], fontsize=5.2, va="center", ha="left", clip_on=False)
    ax.set_yticks(y_metrics, [x[1] for x in metric_specs])
    ax.set_xlabel("Standardized drug − control change")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.34))
    clean_axis(ax, grid=True)

    ax = fig.add_subplot(bottom_grid[0, 0])
    panel_label(ax, "c")
    title(ax, "Cross-drug phenotype")
    phenotype_rows = []
    for cohort in ["Psilocybin", "DMT", "LSD"]:
        frame = effects_frame[effects_frame.Cohort == cohort].set_index("metric")
        x = frame.loc["Manifold dimensionality", "estimate"]
        y = frame.loc["ROI NGSC", "estimate"]
        entropy = frame.loc["Occupancy entropy", "estimate"]
        phenotype_rows.append({"Cohort": cohort, "DimensionalityEffect": x, "NGSCEffect": y, "EntropyEffect": entropy})
        ax.scatter(x, y, s=45 + 24 * abs(entropy), color=COLORS[cohort], edgecolor="black", linewidth=0.5)
        ax.annotate(cohort, (x, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=6.3)
    ax.axhline(0, color="#999999", lw=0.55)
    ax.axvline(0, color="#999999", lw=0.55)
    ax.set_xlabel("Standardized dimensionality change")
    ax.set_ylabel("Standardized ROI NGSC change")
    clean_axis(ax)
    sources.append(("c", pd.DataFrame(phenotype_rows)))

    ax = fig.add_subplot(bottom_grid[0, 1])
    panel_label(ax, "d")
    title(ax, "Within-study percentage change")
    percent_rows = []
    for cohort in ["Psilocybin", "DMT", "LSD"]:
        drug, control = condition_map[cohort]
        frame = all_data[all_data.Cohort == cohort]
        for value, label in [("Dimensionality", "Dimensionality"), ("ROI_NGSC", "ROI NGSC")]:
            wide = frame.pivot(index="SubjectID", columns="Condition", values=value).dropna()
            pct = 100 * (wide[drug] - wide[control]) / wide[control]
            lo, hi = np.quantile([ctx.rng.choice(pct, len(pct)).mean() for _ in range(5000)], [0.025, 0.975])
            percent_rows.append({"Cohort": cohort, "Metric": label, "Mean": pct.mean(), "CI_low": lo, "CI_high": hi})
    percent = pd.DataFrame(percent_rows)
    for index, metric in enumerate(["Dimensionality", "ROI NGSC"]):
        frame = percent[percent.Metric == metric]
        x = np.arange(3) + (index - 0.5) * 0.22
        ax.errorbar(x, frame.Mean, yerr=[frame.Mean - frame.CI_low, frame.CI_high - frame.Mean], fmt="o", markersize=3.7, capsize=2, color="#222222" if index == 0 else COLORS["After"], label=metric)
    ax.axhline(0, color="#888888", lw=0.6)
    ax.set_xticks(range(3), ["Psilocybin", "DMT", "LSD"], rotation=20, ha="right")
    ax.set_ylabel("Drug − control (%)")
    ax.legend()
    clean_axis(ax)
    sources.append(("d", percent))

    ax = fig.add_subplot(bottom_grid[0, 2])
    panel_label(ax, "e")
    title(ax, "Cross-cohort contrasts")
    contrast_rows = []
    for label in [x[1] for x in metric_specs]:
        values = {cohort: effects_frame[(effects_frame.Cohort == cohort) & (effects_frame.metric == label)].iloc[0] for cohort in ["Psilocybin", "DMT", "LSD"]}
        for first, second in [("Psilocybin", "LSD"), ("DMT", "LSD"), ("Psilocybin", "DMT")]:
            row_a = type("C", (), {"effect_dz": values[first].effect_dz, "n": int(values[first].n)})
            row_b = type("C", (), {"effect_dz": values[second].effect_dz, "n": int(values[second].n)})
            z, p = independent_effect_difference(row_a, row_b)
            contrast_rows.append({"Metric": label, "Comparison": f"{first} vs {second}", "z": z, "p": p})
    formal = pd.DataFrame(contrast_rows)
    formal["q_Holm"] = holm_adjust(formal.p)
    formal = formal.sort_values("p")
    y = np.arange(len(formal))[::-1]
    ax.axvline(0, color="#888888", lw=0.6)
    ax.scatter(formal.z, y, c=np.where(formal.q_Holm < 0.05, "#222222", "white"), edgecolor="#222222", s=21, linewidth=0.6)
    metric_short = {"Manifold dimensionality": "Dimensionality", "Transition rate": "Transition", "Occupancy entropy": "Entropy", "ROI NGSC": "ROI NGSC"}
    comparison_short = {"Psilocybin vs LSD": "P−L", "DMT vs LSD": "D−L", "Psilocybin vs DMT": "P−D"}
    ax.set_yticks(y, [f"{metric_short[r.Metric]} · {comparison_short[r.Comparison]}" for _, r in formal.iterrows()])
    ax.tick_params(axis="y", labelsize=5.6)
    ax.set_xlabel("Cross-cohort z")
    clean_axis(ax, grid=True)
    stats_rows.extend(formal.to_dict("records"))
    sources.append(("e", formal))

    fig.subplots_adjust(left=0.07, right=0.88, bottom=0.09, top=0.95)
    export_figure(fig, ctx.fig_dir, 6)
    plt.close(fig)
    ctx.save_source(6, sources)
    ctx.save_stats(6, stats_rows)


def write_legends(ctx: BuildContext) -> None:
    text = """# Figure legends

## Figure 1 | Study design and multiscale analytical framework
Participant-by-session sampling and the matched vertex, ROI, network-geometric and recurrent-state analyses. The methylphenidate session is labelled as an active control throughout.

## Figure 2 | Psilocybin produces a scale-dependent dissociation in complexity
Small points and connecting lines represent participant-level acute observations; interval estimates are 95% participant-bootstrap confidence intervals. The cortical map is an unthresholded descriptive effect map and is not vertexwise inferential evidence.

## Figure 3 | Psilocybin selectively reorganizes network geometry
Network-to-global and inter-network Procrustes-distance changes are displayed as psilocybin minus methylphenidate control. Filled heatmap markers denote FDR-corrected effects; open markers denote nominal uncorrected effects. MDS is descriptive and uses a common coordinate system.

## Figure 4 | Psilocybin restructures recurrent-state dynamics
LEiDA uses 30-TR sliding windows and six scan-specific k-means states. Transition matrices, kinetics and occupancy were recomputed from stored ROI time series with deterministic eigenvector orientation and state alignment; state-network composition uses the canonical centroid export. Intervals are participant-bootstrap 95% confidence intervals.

## Figure 5 | Persistent post-acute network-geometric reorganization
Acute effects compare psilocybin with methylphenidate control; post-acute effects compare the three-week follow-up with baseline. Effects are standardized within each metric. Thin trajectories show participants and the dark line shows the participant mean.

## Figure 6 | Cross-drug replication and divergence
Effects are standardized within each cohort because parcellations and acquisition designs differ. Psilocybin, DMT and LSD effects are paired within study. Cross-cohort contrasts test standardized effect differences and are Holm corrected across displayed comparisons.

Across figures, MPH denotes methylphenidate active control and PSI denotes psilocybin; n denotes participants, not scans. Exact estimates, confidence intervals, p values, multiplicity-adjusted values and the observations underlying every graph are supplied in `statistics/` and `source_data/`.
"""
    (ctx.output / "figure_legends.md").write_text(text)


def write_parity(ctx: BuildContext) -> None:
    primary = ctx.data.primary()
    cross = ctx.data.cross_drug()
    canonical_path = ctx.cache_dir / "leida_recomputed.csv"
    dynamics = pd.read_csv(canonical_path) if canonical_path.exists() else ctx.data.dynamics()
    dynamics = dynamics[(dynamics.Cohort == "Psilocybin")] if "Cohort" in dynamics else dynamics
    checks = [
        ("ROI CHARM control mean", primary.loc[primary.Condition == "Placebo", "QED"].mean(), 15.10),
        ("ROI CHARM psilocybin mean", primary.loc[primary.Condition == "Psychedelic", "QED"].mean(), 12.98),
        ("ROI NGSC control mean", primary.loc[primary.Condition == "Placebo", "NGSC"].mean(), 0.683),
        ("ROI NGSC psilocybin mean", primary.loc[primary.Condition == "Psychedelic", "NGSC"].mean(), 0.646),
        ("Transition rate control mean", dynamics.loc[dynamics.Condition == "Placebo", "SwitchRate"].mean(), 0.500),
        ("Transition rate psilocybin mean", dynamics.loc[dynamics.Condition == "Psychedelic", "SwitchRate"].mean(), 0.459),
        ("DMT dimensionality control mean", cross.loc[(cross.Cohort == "DMT") & (cross.Condition == "Placebo"), "Dimensionality"].mean(), 8.28),
        ("DMT dimensionality drug mean", cross.loc[(cross.Cohort == "DMT") & (cross.Condition == "DMT"), "Dimensionality"].mean(), 6.70),
        ("LSD dimensionality control mean", cross.loc[(cross.Cohort == "LSD") & (cross.Condition == "Placebo"), "Dimensionality"].mean(), 16.14),
        ("LSD dimensionality drug mean", cross.loc[(cross.Cohort == "LSD") & (cross.Condition == "LSD"), "Dimensionality"].mean(), 16.08),
    ]
    rows = []
    for label, regenerated, manuscript in checks:
        tolerance = max(abs(manuscript) * 0.02, 0.002)
        rows.append({"Claim": label, "Regenerated": regenerated, "ManuscriptReference": manuscript, "AbsoluteDifference": abs(regenerated - manuscript), "Status": "PASS" if abs(regenerated - manuscript) <= tolerance else "REVIEW"})
    frame = pd.DataFrame(rows)
    header = "| " + " | ".join(frame.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None)]
    lines = ["# Manuscript parity", "", "Canonical figure values are compared with selected numerical claims. `REVIEW` means the manuscript and figure pipeline do not share the same analysis version.", "", header, separator, *body, "", "LEiDA inferential p-values are intentionally not treated as parity targets because the repository contains mutually incompatible historical reports. The canonical participant-paired results are in `statistics/Fig4_statistics.csv`."]
    (ctx.output / "manuscript_parity.md").write_text("\n".join(lines) + "\n")


def write_data_availability(ctx: BuildContext, leida_metrics: pd.DataFrame | None) -> None:
    primary = ctx.data.primary()
    vertex = ctx.data.vertex_charm()
    cross = ctx.data.cross_drug()
    if leida_metrics is None:
        cache = ctx.cache_dir / "leida_recomputed.csv"
        leida_metrics = pd.read_csv(cache) if cache.exists() else pd.DataFrame()
    rows = [
        ("1", "Session design", "BL_code/outputs/csv_exports/results.csv", len(primary), "Complete", "101 retained scans across seven participants"),
        ("2", "ROI CHARM and ROI/vertex NGSC", "BL_code/outputs/csv_exports/results.csv", len(primary), "Complete", "ROI CHARM reproduces manuscript means 15.10 and 12.98"),
        ("2", "Vertex CHARM", "BL_code/outputs_vertex/vertex_charm_latdim1000_all_scans.csv", int(vertex.QED.notna().sum()), "Acute only", "Seven active-control and seven psilocybin observations; longitudinal QED cells are empty"),
        ("2", "Vertex NGSC cortical map", "BL_code/outputs/vertex_wise_analysis/Psychedelic-Placebo_SD_tstat.dscalar.nii", 1, "Complete", "Unthresholded descriptive t-statistic map"),
        ("3, 5", "Network geometry", "BL_code/outputs/csv_exports/GlobalTbl.csv; netproc_tbl.csv", len(ctx.data.network_pairs()), "Complete", "Manuscript ROI-scale CHARM geometry exports"),
        ("4", "Acute LEiDA kinetics and transitions", "Recomputed from stored per-subject ROI time series", int((leida_metrics.Cohort == "Psilocybin").sum()) if not leida_metrics.empty else 0, "Complete, version review", "Deterministic recomputation disagrees with historical manuscript kinetics; see manuscript_parity.md"),
        ("4", "State centroids and network composition", "BL_code/outputs/leida_viz_data", len(ctx.data.state_centroids()), "Complete", "Six-state canonical exports"),
        ("5", "Longitudinal LEiDA kinetics", "BL_code/outputs/csv_exports/DynTbl.csv", len(ctx.data.dynamics()), "Complete, legacy", "Used only where acute-only recomputation cannot cover baseline/follow-up"),
        ("6", "DMT validation", "DMT_Processed_Metrics_Analysis_112ROI_20251212_124215.mat", cross[cross.Cohort == "DMT"].SubjectID.nunique(), "Complete, version review", "20 paired participants; stored dimensionality means differ from the manuscript"),
        ("6", "LSD validation", "processed_fmri_NIFTI_metrics_ALL_333ROI_20251212_124805_runrun-03.mat", cross[cross.Cohort == "LSD"].SubjectID.nunique(), "Complete", "15 paired participants"),
    ]
    frame = pd.DataFrame(rows, columns=["Figure", "Analysis", "Repository source", "Available n", "Status", "Notes"])
    header = "| " + " | ".join(frame.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    body = ["| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |" for row in frame.itertuples(index=False, name=None)]
    text = "\n".join([
        "# Figure data availability",
        "",
        "This audit records which repository objects support each main figure. `Available n` denotes scans, rows or participants as described in the Notes column.",
        "",
        header,
        separator,
        *body,
        "",
    ])
    (ctx.output / "data_availability.md").write_text(text)


def validate_outputs(ctx: BuildContext, figures: list[int]) -> None:
    rows = []
    for number in figures:
        for extension in ["pdf", "png", "tiff"]:
            path = ctx.fig_dir / f"Low_Fig{number}.{extension}"
            if not path.exists() or path.stat().st_size == 0:
                raise RuntimeError(f"Missing output: {path}")
            entry = {"Figure": number, "Format": extension, "Bytes": path.stat().st_size}
            if extension in {"png", "tiff"}:
                with Image.open(path) as image:
                    entry.update({"WidthPixels": image.width, "HeightPixels": image.height, "Mode": image.mode})
                    if image.width < 1800:
                        raise RuntimeError(f"{path} is narrower than 1800 pixels")
            rows.append(entry)
        source = ctx.source_dir / f"Fig{number}.csv"
        if not source.exists() or pd.read_csv(source, low_memory=False).empty:
            raise RuntimeError(f"Missing or empty source data: {source}")
    pd.DataFrame(rows).to_csv(ctx.output / "validation_report.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Nature Neuroscience figures for the CHARM manuscript")
    parser.add_argument("--figure", default="all", help="1-6 or all")
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / "BL_code/outputs/nature_neuroscience")
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--force-leida", action="store_true")
    args = parser.parse_args()
    apply_style()
    ctx = BuildContext(args.input_root.resolve(), args.output_root.resolve(), args.seed, args.force_leida)
    validation = ctx.data.validate()
    (ctx.output / "input_validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True))
    figures = list(range(1, 7)) if args.figure == "all" else [int(args.figure)]
    leida_metrics = transitions = None
    if False:  # state-specific figure4 retired 2026-10-15; kinetics now from per-scan MATLAB tables
        leida_metrics, transitions = recompute_leida(ctx.root, ctx.cache_dir, ctx.data.state_centroids(), args.seed, args.force_leida)
    builders = {
        1: lambda: figure1(ctx),
        2: lambda: figure2(ctx),
        3: lambda: figure3(ctx),
        4: lambda: figure4_kinetics(ctx),
        5: lambda: figure5(ctx),
        6: lambda: figure6(ctx, load_perscan_leida(ctx.root)),
    }
    for number in figures:
        print(f"Building Figure {number}", flush=True)
        builders[number]()
    pd.DataFrame(ctx.all_stats).to_csv(ctx.stats_dir / "all_figure_statistics.csv", index=False)
    ctx.data.manifest().to_csv(ctx.output / "data_manifest.csv", index=False)
    write_legends(ctx)
    write_parity(ctx)
    write_data_availability(ctx, leida_metrics)
    validate_outputs(ctx, figures)
    print(f"Finished: {ctx.output}")


if __name__ == "__main__":
    main()
