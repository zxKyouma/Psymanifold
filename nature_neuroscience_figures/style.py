from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image


MM_TO_INCH = 1 / 25.4
FULL_WIDTH = 183 * MM_TO_INCH

COLORS = {
    "Baseline": "#666666",
    "Placebo": "#0072B2",
    "Methylphenidate control": "#0072B2",
    "Psychedelic": "#CC79A7",
    "Psilocybin": "#CC79A7",
    "After": "#E69F00",
    "Between": "#999999",
    "DMT": "#009E73",
    "LSD": "#D55E00",
}

DISPLAY_CONDITION = {
    "Baseline": "Baseline",
    "Placebo": "Methylphenidate\ncontrol",
    "Psychedelic": "Psilocybin",
    "After": "Three-week\nfollow-up",
    "Between": "Between",
}

NETWORKS = ["DMN", "VIS", "FP", "SAL", "DA", "VA", "AUD", "SM"]
NETWORK_LABELS = {
    "DMN": "Default mode",
    "VIS": "Visual",
    "FP": "Frontoparietal",
    "SAL": "Salience",
    "DA": "Dorsal attention",
    "VA": "Ventral attention",
    "AUD": "Auditory",
    "SM": "Somatomotor",
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7.5,
            "axes.titleweight": "bold",
            "axes.linewidth": 0.6,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "lines.linewidth": 1.0,
            "patch.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def clean_axis(ax: plt.Axes, grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis="x", color="#D8D8D8", linewidth=0.45, zorder=0)
    else:
        ax.grid(False)


def panel_label(ax: plt.Axes, label: str, x: float = -0.13, y: float = 1.08) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
        clip_on=False,
    )


def export_figure(fig: plt.Figure, output_dir: Path, number: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"Low_Fig{number}"
    paths = [stem.with_suffix(".pdf"), stem.with_suffix(".png"), stem.with_suffix(".tiff")]
    fig.savefig(paths[0], metadata={"Creator": "CHARM Nature figure pipeline"})
    fig.savefig(paths[1], dpi=300)
    fig.savefig(paths[2], dpi=600, format="tiff")
    with Image.open(paths[2]) as image:
        if image.mode != "RGB":
            image.convert("RGB").save(paths[2], format="TIFF", dpi=(600, 600))
    return paths
