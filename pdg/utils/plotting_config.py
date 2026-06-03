from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib as mpl

# Nature Methods full text width (two-column)
FULL_WIDTH_IN: float = 7.2

# Standard hatch patterns for bar plots
STANDARD_HATCH_PATTERN: str = "/"  # Single hatch for primary distinction
STANDARD_HATCH_PATTERN_DENSE: str = "///"  # Triple hatch for overlay/secondary distinction

# Standard linewidths for consistent styling
STANDARD_REFERENCE_LINE_WIDTH: float = 0.7  # For axhline/axvline reference lines
STANDARD_BAR_EDGE_WIDTH: float = 0.5  # For bar edge linewidth

# Standard alpha/transparency values
STANDARD_BAR_ALPHA: float = 0.8  # Standard bar transparency
STANDARD_BAR_ALPHA_OVERLAY: float = 1.0  # Full opacity for hatched overlays
STANDARD_BAR_ALPHA_SOLID: float = 0.85  # Slightly more opaque for solid bars
STANDARD_LEGEND_PATCH_ALPHA: float = 0.8  # Legend patch transparency
STANDARD_REFERENCE_LINE_ALPHA: float = 0.7  # Reference line transparency
STANDARD_THRESHOLD_LINE_ALPHA: float = 0.8  # Threshold line transparency

# Standard grid settings
STANDARD_GRID_ALPHA: float = 0.2  # Grid line transparency
STANDARD_GRID_LINESTYLE: str = "-"  # Grid line style (solid)
STANDARD_GRID_LINEWIDTH: float = 0.5  # Grid line width

# Standard marker sizes
STANDARD_SCATTER_MARKER_SIZE: float = 10  # Scatter plot marker size
STANDARD_JOINTPLOT_MARKER_SIZE: float = 10  # Jointplot scatter marker size
STANDARD_LEGEND_MARKER_SIZE: float = 10  # Legend marker size
STANDARD_SCATTER_MARKER_ALPHA_OVERLAY: float = 0.7  # Scatter plot marker alpha for overlay

# Standard errorbar settings
STANDARD_ERRORBAR_CAPSIZE: float = 1.0  # Size of errorbar caps (matches rcParams errorbar.capsize)
STANDARD_ERRORBAR_LINEWIDTH: float = 0.5  # Line width of errorbar lines


def apply_pub_rcparams(*, font_family: str = "sans-serif") -> None:
    """Apply publication-friendly Matplotlib rcParams.

    Notes
    -----
    - Tuned assuming final-size figures (avoid resizing in Illustrator).
    - PDF fonttype=42 keeps text editable in Illustrator.
    - Only sets parameters that exist in the current matplotlib version.
    """

    rcparams_dict = {
        # Illustrator-friendly editable text in PDF
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # Font fallback chain
        "font.family": font_family,
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        # Typography (tuned for small, final-size figures)
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "legend.title_fontsize": 6,
        # Strokes tuned for print
        "lines.linewidth": 1.0,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.markersize": 4,
        "patch.linewidth": 0.6,
        "hatch.linewidth": 0.4,
        # Error bars (only errorbar.capsize exists in this matplotlib version)
        "errorbar.capsize": 1.5,
        # Boxplot defaults (seaborn/matplotlib)
        "boxplot.boxprops.linewidth": 0.7,
        "boxplot.whiskerprops.linewidth": 0.7,
        "boxplot.capprops.linewidth": 0.7,
        "boxplot.medianprops.linewidth": 0.8,
        "boxplot.flierprops.markeredgewidth": 0.6,
        # Export defaults
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.transparent": False,
    }
    
    mpl.rcParams.update(rcparams_dict)


def figsize_from_full_width(*, width_frac: float, aspect: float) -> tuple[float, float]:
    """Compute (width_in, height_in) from FULL_WIDTH_IN.

    width_in = FULL_WIDTH_IN * width_frac
    height_in = width_in * aspect

    Args:
        width_frac: Fraction of full width in inches. Must be > 0.
        aspect: Height/width ratio. Must be > 0.

    Returns:
        (width_in, height_in)
    """

    if not isinstance(width_frac, (float, int)) or width_frac <= 0:
        raise ValueError(f"width_frac must be > 0; got {width_frac!r}")
    if not isinstance(aspect, (float, int)) or aspect <= 0:
        raise ValueError(f"aspect must be > 0; got {aspect!r}")

    width_in = float(FULL_WIDTH_IN) * float(width_frac)
    height_in = width_in * float(aspect)
    return width_in, height_in


def save_pdf_png(
    fig,
    out_path: Union[str, Path],
    *,
    dpi_png: int = 300,
) -> tuple[str, str]:
    """Save a figure as both PDF and PNG.

    Args:
        fig: Matplotlib figure.
        out_path: Output path. If it ends with `.png` or `.pdf`, the suffix is
            replaced for the other format.
        dpi_png: DPI used for PNG.

    Returns:
        (pdf_path, png_path) as strings.
    """

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = out_path.suffix.lower()
    # Only treat .png/.pdf as valid extensions; anything else is part of the base filename
    if suffix in {".png", ".pdf"}:
        base = out_path.with_suffix("")
    else:
        # Treat as base path (no extension or extension is not .png/.pdf)
        base = out_path

    pdf_path = base.with_suffix(".pdf")
    png_path = base.with_suffix(".png")

    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=dpi_png)

    return str(pdf_path), str(png_path)
