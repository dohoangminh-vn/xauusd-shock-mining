"""Publication figure defaults shared by all notebooks (implemented)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.config import RESULTS_FIGURES_DIR

# Okabe-Ito colour-blind-safe palette
OKABE_ITO: Dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
SPLIT_COLORS = {"train": OKABE_ITO["blue"], "val": OKABE_ITO["orange"], "test": OKABE_ITO["vermillion"]}


def configure_publication_matplotlib() -> None:
    """Vector-safe matplotlib defaults (Type 42 fonts, clean axes, Okabe-Ito cycle)."""
    import matplotlib as mpl
    from cycler import cycler

    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": cycler(color=list(OKABE_ITO.values())[1:]),
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: Any, stem: str, output_dir: Path = RESULTS_FIGURES_DIR, also_png: bool = True) -> Path:
    """Save ``<stem>.pdf`` (report) and optionally a 300-DPI ``<stem>.png`` (README/slides).

    Naming convention: ``<owner>_<topic>`` e.g. ``tv1_qqplot_logret``, ``tv4_pr_curves_cv``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf")
    if also_png:
        fig.savefig(output_dir / f"{stem}.png", format="png", dpi=300)
    return pdf_path
