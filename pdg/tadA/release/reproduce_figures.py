"""Reproduce all release figures for the TadA module from the released CSVs.

Inputs (default ``--data-dir = ./data``):
    round1_log_enrich.csv   columns: name, log_enrich_{1,2}, log_enrich, sequence,
                                     log_prob, model, num_muts
    round2_log_enrich.csv   columns: name, log_enrich_{1,2,3}, median_log_enrichment,
                                     log_enrich, sequence, log_prob, model, num_muts
    potts_classifier_clean.pt   (only needed with --rescore)

Outputs (default ``--out-dir = ./figures``):
    01_regression_fit.{png,pdf}
    02_r1_replicates.{png,pdf}                  (overlap controls highlighted)
    03_r2_replicates.{png,pdf}                  (3-panel; overlap controls highlighted)
    05_r1_colored_by_muts.{png,pdf}
    06_r1_colored_by_model.{png,pdf}
    07_r2_colored_by_muts.{png,pdf}
    08_r2_colored_by_model.{png,pdf}
    09_histogram_both_rounds_bootstrap.{png,pdf}
    score_vs_wt_distance_experimental_{fmif,esm3}_with_distributions.{png,pdf}
    score_vs_wt_distance_log_prob_{fmif,esm3}_with_distributions.{png,pdf}
    experimental_log_enrich_histogram.{png,pdf}

With --rescore, log_prob is recomputed from sequences via the clean Potts
predictor (requires GPU + potts_classifier_clean.pt) and the result replaces
the shipped column before figures are drawn.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import scipy.stats
import seaborn as sns

from pdg.utils.plotting_config import (
    apply_pub_rcparams,
    figsize_from_full_width,
    save_pdf_png,
    STANDARD_GRID_ALPHA,
    STANDARD_GRID_LINESTYLE,
    STANDARD_GRID_LINEWIDTH,
    STANDARD_REFERENCE_LINE_WIDTH,
    STANDARD_REFERENCE_LINE_ALPHA,
    STANDARD_JOINTPLOT_MARKER_SIZE,
    STANDARD_SCATTER_MARKER_ALPHA_OVERLAY,
)

apply_pub_rcparams()

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"
DEFAULT_OUT_DIR = SCRIPT_DIR / "figures"


# ---------------------------------------------------------------------------
# Re-scoring (optional)
# ---------------------------------------------------------------------------

def rescore_log_prob(df: pd.DataFrame, predictor_path: Path, device: str) -> pd.DataFrame:
    """Replace the ``log_prob`` column by re-running the clean Potts predictor.

    Loads the checkpoint from ``predictor_path`` directly (no dependency on the
    hardcoded path in ``pdg.tadA.sampling.predictor.load_predictor_model``).
    """
    import torch
    from pdg.tadA.sampling.predictor import (
        PottsClassifier,
        get_clean_predictor_log_prob_of_sequences,
    )
    dev = torch.device(device)
    model = PottsClassifier(86, 21)
    model.load_state_dict(torch.load(str(predictor_path), weights_only=True))
    model.to(dev).eval()
    seqs = df["sequence"].values
    log_probs = get_clean_predictor_log_prob_of_sequences(seqs, model).detach().cpu().numpy()
    df = df.copy()
    df["log_prob"] = log_probs
    return df


# ---------------------------------------------------------------------------
# Overlap set + per-round median
# ---------------------------------------------------------------------------

def get_overlap(r1_df: pd.DataFrame, r2_df: pd.DataFrame):
    """Identify control variants present in both rounds by name pattern."""
    is_ctrl = r2_df["name"].map(
        lambda x: (
            x.startswith("fmif-0")
            or x.startswith("esm3-0")
            or x.startswith("wt_2")
            or x.startswith("wt_3")
        )
    )
    names = [n for n in r2_df[is_ctrl]["name"].values if n in r1_df["name"].values]
    r1_ov = r1_df[r1_df["name"].isin(names)].sort_values("name").reset_index(drop=True)
    r2_ov = r2_df[r2_df["name"].isin(names)].sort_values("name").reset_index(drop=True)
    return names, r1_ov, r2_ov


def r1_median(df: pd.DataFrame) -> np.ndarray:
    """R1 median log enrichment is stored in the ``log_enrich`` column."""
    return df["log_enrich"].values


def r2_median(df: pd.DataFrame) -> np.ndarray:
    """R2 unmapped median log enrichment is stored in ``median_log_enrichment``."""
    return df["median_log_enrichment"].values


# ---------------------------------------------------------------------------
# Plot 01: regression fit (R1 vs R2 medians on overlap variants)
# ---------------------------------------------------------------------------

def fig_regression_fit(r1_ov, r2_ov, fit):
    r1_le = r1_median(r1_ov)
    r2_le = r2_median(r2_ov)

    x_line = np.linspace(r2_le.min() - 0.3, r2_le.max() + 0.3, 100)
    y_line = fit.slope * x_line + fit.intercept

    fig, ax = plt.subplots(figsize=figsize_from_full_width(width_frac=0.5, aspect=1.0))
    ax.scatter(r2_le, r1_le, zorder=3)
    ax.plot(x_line, y_line, "k--", lw=1.2,
            label=f"R² = {fit.rvalue**2:.2f}\ny = {fit.slope:.3f}x + {fit.intercept:.3f}")
    ax.set(xlabel="Round 2 median log enrichment", ylabel="Round 1 median log enrichment")
    ax.legend()
    sns.despine()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plots 02 / 03: replicate-pair scatter with overlap controls highlighted
# ---------------------------------------------------------------------------

def fig_replicates_with_overlap(df, df_ov, name_to_color, pairs, title):
    """Replicate-pair scatter with control-overlap variants colored by R1 LE.

    All variants in light gray, overlap controls colored via ``name_to_color``
    (viridis cmap, shared across panels), WT in red.
    """
    import matplotlib.colors as mcolors
    n = len(pairs)
    if n == 1:
        fig, axes = plt.subplots(figsize=figsize_from_full_width(width_frac=0.5, aspect=1.0))
        axes = [axes]
    else:
        w, h = figsize_from_full_width(width_frac=1.0, aspect=1 / n)
        fig, axes = plt.subplots(1, n, figsize=(w, h))
        axes = list(axes)

    color_values = [name_to_color[name] for name in df_ov["name"].values] if len(df_ov) else []
    if color_values:
        norm = mcolors.Normalize(vmin=min(color_values), vmax=max(color_values))
    else:
        norm = None

    last_sc = None
    for ax, (i, j) in zip(axes, pairs):
        xi, xj = f"log_enrich_{i}", f"log_enrich_{j}"
        ax.scatter(df[xi], df[xj], alpha=0.4, s=10, color="lightgray",
                   label="All variants", rasterized=True)
        if len(df_ov) > 0:
            last_sc = ax.scatter(
                df_ov[xi], df_ov[xj],
                alpha=0.9, s=20,
                c=color_values,
                cmap="viridis",
                norm=norm,
                label="Overlap controls",
                rasterized=True,
            )
        wt = df[df["name"].str.contains("wt")]
        ax.scatter(wt[xi], wt[xj], alpha=1.0, color="red",
                   edgecolors="black", linewidth=0.5, label="TadA")
        if n == 1:
            ax.set(xlabel=f"Log Enrichment {i}", ylabel=f"Log Enrichment {j}",
                   title=title)
        else:
            ax.set(xlabel=f"Log Enrichment {i}", ylabel=f"Log Enrichment {j}",
                   title=f"{title}: Rep {i} vs Rep {j}")
        ax.legend(loc="lower right")
    sns.despine(fig=fig)
    fig.tight_layout()
    if n > 1:
        fig.subplots_adjust(wspace=0.4)
    if last_sc is not None:
        cbar = fig.colorbar(last_sc, ax=axes, fraction=0.046, pad=0.04)
        cbar.set_label("Round 1 median log enrichment", rotation=270, labelpad=20)
    return fig


# ---------------------------------------------------------------------------
# Plots 05/07 + 06/08: replicate-pair scatter
# ---------------------------------------------------------------------------

def _pair_axes(pairs):
    n = len(pairs)
    if n == 1:
        fig, ax = plt.subplots(figsize=figsize_from_full_width(width_frac=0.5, aspect=1.0))
        return fig, [ax]
    w, h = figsize_from_full_width(width_frac=1.0, aspect=1 / n)
    fig, axes = plt.subplots(1, n, figsize=(w, h))
    return fig, list(axes)


def _panel_colored_by_muts(ax, df, xi, xj):
    scatter = ax.scatter(df[xi], df[xj], alpha=0.5, c=df["num_muts"], cmap="viridis",
                         rasterized=True)
    wt = df[df["name"].str.contains("wt")]
    ax.scatter(wt[xi], wt[xj], alpha=1.0, color="red",
               edgecolors="black", linewidth=0.5, label="TadA")
    return scatter


def _panel_colored_by_model(ax, df, xi, xj):
    wt = df[df["name"].str.contains("wt")]
    esm = df[df["name"].str.contains("esm")]
    fmif = df[df["name"].str.contains("fmif")]
    ax.scatter(fmif[xi], fmif[xj], alpha=0.3, color="hotpink", marker="o", s=15,
               label="FMIF", rasterized=True)
    ax.scatter(esm[xi], esm[xj], alpha=0.4, color="steelblue", marker="x", s=15,
               linewidth=1.0, label="ESM3", rasterized=True)
    ax.scatter(wt[xi], wt[xj], alpha=1.0, color="red",
               edgecolors="black", linewidth=0.5, s=40, marker="o", label="TadA")


def _finish_panel(ax, i, j):
    ax.set_xlabel(f"Log Enrichment {i}")
    ax.set_ylabel(f"Log Enrichment {j}")
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.vlines(x=0.0, ymin=ylim[0], ymax=ylim[1], linestyle="--", color="grey",
              label="Class Boundary")
    ax.hlines(y=0.0, xmin=xlim[0], xmax=xlim[1], linestyle="--", color="grey")
    ax.set(xlim=xlim, ylim=ylim)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def fig_colored_by_muts(df, pairs, title=""):
    sns.set_style("white")
    fig, axes = _pair_axes(pairs)
    last_scatter = None
    for ax, (i, j) in zip(axes, pairs):
        last_scatter = _panel_colored_by_muts(ax, df, f"log_enrich_{i}", f"log_enrich_{j}")
        _finish_panel(ax, i, j)
        ax.legend(frameon=True, fancybox=True, shadow=False)
    if title:
        fig.suptitle(title)
    sns.despine(fig=fig)
    fig.tight_layout()
    if len(axes) > 1:
        fig.subplots_adjust(wspace=0.4)
    cbar = fig.colorbar(last_scatter, ax=axes, fraction=0.046, pad=0.04)
    cbar.set_label("Number of Mutations", rotation=270, labelpad=20)
    return fig


def fig_colored_by_model(df, pairs, title=""):
    sns.set_style("white")
    fig, axes = _pair_axes(pairs)
    for ax, (i, j) in zip(axes, pairs):
        _panel_colored_by_model(ax, df, f"log_enrich_{i}", f"log_enrich_{j}")
        _finish_panel(ax, i, j)
        ax.legend(frameon=True, fancybox=True, shadow=False)
    if title:
        fig.suptitle(title)
    sns.despine(fig=fig)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plot 09: bootstrap mapping histogram
# ---------------------------------------------------------------------------

def bootstrap_mappings(r1_le, r2_le, n_boot=1000, seed=0):
    """Bootstrap linear fits over the overlap variants (n = len(r1_le) draws
    with replacement per iteration). Returns (slopes, intercepts)."""
    rng = np.random.default_rng(seed)
    n = len(r1_le)
    slopes = np.empty(n_boot)
    intercepts = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f = scipy.stats.linregress(r2_le[idx], r1_le[idx])
        slopes[k] = f.slope
        intercepts[k] = f.intercept
    return slopes, intercepts


def fig_histogram_both_rounds_bootstrap(
    r1_df, r2_df, slope, intercept, slopes_boot, intercepts_boot,
    bins=100, alpha=0.8,
):
    r2_full = r2_median(r2_df)
    mapped_medians = np.array([
        np.median(r2_full * s + b)
        for s, b in zip(slopes_boot, intercepts_boot)
    ])
    order = np.argsort(mapped_medians)
    n_boot = len(slopes_boot)
    i05 = order[int(0.05 * n_boot)]
    i95 = order[int(0.95 * n_boot)]

    sns.set_style("white")
    fig_w, fig_h = figsize_from_full_width(width_frac=0.6, aspect=0.75)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    sns.histplot(x=r2_full * slopes_boot[i95] + intercepts_boot[i95],
                 bins=bins, alpha=alpha, color="lightgray",
                 label="ProteinGuided (95th percentile)", ax=ax)
    sns.histplot(x=r2_full * slopes_boot[i05] + intercepts_boot[i05],
                 bins=bins, alpha=alpha, color="goldenrod",
                 label="ProteinGuided (5th percentile)", ax=ax)
    sns.histplot(x=r2_full * slope + intercept,
                 bins=bins, alpha=0.4, color="hotpink",
                 label="ProteinGuided", ax=ax)
    sns.histplot(x=r1_median(r1_df),
                 bins=bins, alpha=alpha, color="teal",
                 label="Unguided", ax=ax)
    ax.axvline(x=0, linestyle="--", color="gray",
               linewidth=STANDARD_REFERENCE_LINE_WIDTH,
               alpha=STANDARD_REFERENCE_LINE_ALPHA,
               label="Low vs. High Activity Threshold")

    ax.set_xlabel("Log Enrichment")
    ax.set_ylabel("Count")

    all_x = np.concatenate([
        r1_median(r1_df),
        r2_full * slope + intercept,
        r2_full * slopes_boot[i05] + intercepts_boot[i05],
        r2_full * slopes_boot[i95] + intercepts_boot[i95],
    ])
    x_min, x_max = float(np.min(all_x)), float(np.max(all_x))
    x_range = x_max - x_min
    ax.set_xlim(x_min - 0.1 * x_range, x_max + 0.1 * x_range)

    ax.grid(True, alpha=STANDARD_GRID_ALPHA, linestyle=STANDARD_GRID_LINESTYLE,
            linewidth=STANDARD_GRID_LINEWIDTH)
    for spine in ax.spines.values():
        spine.set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    order_labels = [
        "Low vs. High Activity Threshold", "Unguided", "ProteinGuided",
        "ProteinGuided (5th percentile)", "ProteinGuided (95th percentile)",
    ]
    lh = dict(zip(labels, handles))
    ax.legend(handles=[lh[l] for l in order_labels if l in lh],
              labels=[l for l in order_labels if l in lh])
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Histogram (Unguided vs ProteinGuided)
# ---------------------------------------------------------------------------

def plot_log_enrichment_histogram(r1_df, r2_df, out_path, bins=100, alpha=0.8):
    sns.set_style("white")
    fig_w, fig_h = figsize_from_full_width(width_frac=0.6, aspect=0.75)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    sns.histplot(data=r2_df, x="log_enrich", bins=bins, alpha=alpha,
                 color="hotpink", label="ProteinGuided", ax=ax)
    sns.histplot(data=r1_df, x="log_enrich", bins=bins, alpha=alpha,
                 color="teal", label="Unguided", ax=ax)
    ax.axvline(x=0, linestyle="--", color="gray",
               linewidth=STANDARD_REFERENCE_LINE_WIDTH,
               alpha=STANDARD_REFERENCE_LINE_ALPHA,
               label="Low vs. High Activity Threshold")
    ax.set_xlabel("Log Enrichment")
    ax.set_ylabel("Count")

    all_x = np.concatenate([r1_df["log_enrich"].values, r2_df["log_enrich"].values])
    x_min, x_max = float(np.min(all_x)), float(np.max(all_x))
    pad = 0.1 * (x_max - x_min)
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.grid(True, alpha=STANDARD_GRID_ALPHA, linestyle=STANDARD_GRID_LINESTYLE,
            linewidth=STANDARD_GRID_LINEWIDTH)
    for spine in ax.spines.values():
        spine.set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    order_labels = ["Low vs. High Activity Threshold", "Unguided", "ProteinGuided"]
    lh = dict(zip(labels, handles))
    ax.legend(handles=[lh[l] for l in order_labels], labels=order_labels)
    fig.tight_layout()
    save_pdf_png(fig, str(out_path), dpi_png=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Score vs WT distance (experimental + predictor variants)
# ---------------------------------------------------------------------------

def plot_score_vs_wt_distance(
    r1_df, r2_df, *, score_col, ylabel, ylim, out_dir: Path, out_stem: str,
    highlight_variants=None,
):
    """One joint plot per model. Mirrors make_tadA_figures.make_figures_score_vs_wt_distance."""
    sns.set_style("white")
    r1_df = r1_df.assign(round="Unguided")
    r2_df = r2_df.assign(round="ProteinGuided")
    combined = pd.concat([r1_df, r2_df], ignore_index=True)

    round_colors = {"Unguided": "teal", "ProteinGuided": "hotpink"}
    for model, title in zip(["fmif", "esm3"], ["FMIF", "ESM3"]):
        model_df = combined[combined["model"] == model].copy()
        _, h = figsize_from_full_width(width_frac=0.5, aspect=1.0)
        g = sns.jointplot(
            data=model_df, x="num_muts", y=score_col, hue="round",
            kind="scatter", palette=["teal", "hotpink"],
            alpha=STANDARD_SCATTER_MARKER_ALPHA_OVERLAY,
            s=STANDARD_JOINTPLOT_MARKER_SIZE, height=h, space=0.1,
        )
        g.figure.suptitle(title, y=0.95)
        g.ax_joint.set_xlabel("Number of Mutations from TadA")
        g.ax_joint.set_ylabel(ylabel)
        g.ax_joint.grid(True, alpha=STANDARD_GRID_ALPHA,
                        linestyle=STANDARD_GRID_LINESTYLE,
                        linewidth=STANDARD_GRID_LINEWIDTH)
        g.ax_joint.set_ylim(ylim)
        g.figure.subplots_adjust(left=0.15, bottom=0.15, top=0.9)

        if highlight_variants:
            for round_name, names in highlight_variants.items():
                if round_name not in round_colors:
                    continue
                mask = (model_df["round"] == round_name) & (model_df["name"].isin(names))
                hl = model_df[mask]
                if len(hl) == 0:
                    continue
                g.ax_joint.scatter(
                    hl["num_muts"], hl[score_col],
                    s=STANDARD_JOINTPLOT_MARKER_SIZE * 2,
                    c=round_colors[round_name], edgecolors="black",
                    linewidths=1, alpha=1.0, marker="o", zorder=10,
                )
                for _, row in hl.iterrows():
                    g.ax_joint.annotate(
                        str(row["name"]).upper(),
                        xy=(row["num_muts"], row[score_col]),
                        xytext=(8, 8), textcoords="offset points",
                        fontsize=7, fontweight="bold", color="black",
                        bbox=dict(boxstyle="round,pad=0.15",
                                  facecolor="white", edgecolor="black",
                                  alpha=0.9, linewidth=0.8),
                        arrowprops=dict(arrowstyle="->",
                                        connectionstyle="arc3,rad=0.3",
                                        color="black", lw=1.2),
                        zorder=11,
                    )

        for artist in g.ax_joint.collections:
            artist.set_rasterized(True)

        legend = g.ax_joint.get_legend()
        if legend is not None:
            legend.set_title(title)
        g.ax_marg_x.set_xlabel("")
        g.ax_marg_y.set_ylabel("")

        save_pdf_png(g.figure, str(out_dir / f"{out_stem}_{model}_with_distributions"),
                     dpi_png=300)
        plt.close(g.figure)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                   help="Directory containing round{1,2}_log_enrich.csv "
                        "(and predictor checkpoint when --rescore).")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                   help="Directory to write figures into.")
    p.add_argument("--rescore", action="store_true",
                   help="Re-run the clean Potts predictor on sequences and "
                        "overwrite the shipped log_prob column before plotting.")
    p.add_argument("--device", default="cuda",
                   help="Torch device for --rescore (default: cuda).")
    p.add_argument("--n-boot", type=int, default=1000,
                   help="Bootstrap iterations for plot 09.")
    p.add_argument("--bootstrap-seed", type=int, default=0,
                   help="RNG seed for bootstrap resampling.")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {args.data_dir}")
    r1_df = pd.read_csv(args.data_dir / "round1_log_enrich.csv")
    r2_df = pd.read_csv(args.data_dir / "round2_log_enrich.csv")
    print(f"  R1: {len(r1_df)} rows | R2: {len(r2_df)} rows")

    if args.rescore:
        predictor_path = args.data_dir / "potts_classifier_clean.pt"
        print(f"Rescoring log_prob via clean predictor ({predictor_path}) ...")
        r1_df = rescore_log_prob(r1_df, predictor_path, args.device)
        r2_df = rescore_log_prob(r2_df, predictor_path, args.device)
        print("  Done.")

    # --- Overlap + linear fit (used by 01 and 09) ---
    names, r1_ov, r2_ov = get_overlap(r1_df, r2_df)
    print(f"Overlap variants for linear fit: {len(names)}")
    fit = scipy.stats.linregress(r2_median(r2_ov), r1_median(r1_ov))
    slope, intercept = fit.slope, fit.intercept
    print(f"  R1 = {slope:.4f} * R2 + {intercept:.4f}    R² = {fit.rvalue**2:.4f}")

    # --- 01: regression fit ---
    fig = fig_regression_fit(r1_ov, r2_ov, fit)
    save_pdf_png(fig, str(args.out_dir / "01_regression_fit"), dpi_png=300)
    plt.close(fig)
    print("Saved 01_regression_fit")

    # --- 02 / 03: replicate scatter with overlap controls highlighted ---
    name_to_r1_le = dict(zip(r1_ov["name"].values, r1_median(r1_ov)))
    fig = fig_replicates_with_overlap(
        r1_df, r1_ov, name_to_r1_le, pairs=[(1, 2)], title="Round 1",
    )
    save_pdf_png(fig, str(args.out_dir / "02_r1_replicates"), dpi_png=300)
    plt.close(fig)
    fig = fig_replicates_with_overlap(
        r2_df, r2_ov, name_to_r1_le, pairs=[(1, 2), (1, 3), (2, 3)], title="Round 2",
    )
    save_pdf_png(fig, str(args.out_dir / "03_r2_replicates"), dpi_png=300)
    plt.close(fig)
    print("Saved 02_r1_replicates / 03_r2_replicates")

    # --- 05 / 06: R1 replicate scatter ---
    r1_pairs = [(1, 2)]
    fig = fig_colored_by_muts(r1_df, r1_pairs, title="Round 1")
    save_pdf_png(fig, str(args.out_dir / "05_r1_colored_by_muts"), dpi_png=300)
    plt.close(fig)
    fig = fig_colored_by_model(r1_df, r1_pairs, title="Round 1")
    save_pdf_png(fig, str(args.out_dir / "06_r1_colored_by_model"), dpi_png=300)
    plt.close(fig)
    print("Saved 05_r1_colored_by_muts / 06_r1_colored_by_model")

    # --- 07 / 08: R2 replicate scatter (3 pairwise panels) ---
    r2_pairs = [(1, 2), (1, 3), (2, 3)]
    fig = fig_colored_by_muts(r2_df, r2_pairs, title="Round 2")
    save_pdf_png(fig, str(args.out_dir / "07_r2_colored_by_muts"), dpi_png=300)
    plt.close(fig)
    fig = fig_colored_by_model(r2_df, r2_pairs, title="Round 2")
    save_pdf_png(fig, str(args.out_dir / "08_r2_colored_by_model"), dpi_png=300)
    plt.close(fig)
    print("Saved 07_r2_colored_by_muts / 08_r2_colored_by_model")

    # --- 09: bootstrap histogram ---
    print(f"Bootstrap ({args.n_boot} iters) ...")
    slopes_b, intercepts_b = bootstrap_mappings(
        r1_median(r1_ov), r2_median(r2_ov),
        n_boot=args.n_boot, seed=args.bootstrap_seed,
    )
    fig = fig_histogram_both_rounds_bootstrap(
        r1_df, r2_df, slope, intercept, slopes_b, intercepts_b,
    )
    save_pdf_png(fig, str(args.out_dir / "09_histogram_both_rounds_bootstrap"), dpi_png=300)
    plt.close(fig)
    print("Saved 09_histogram_both_rounds_bootstrap")

    # --- Log enrichment histogram (Unguided vs ProteinGuided) ---
    plot_log_enrichment_histogram(
        r1_df, r2_df, args.out_dir / "experimental_log_enrich_histogram",
    )
    print("Saved experimental_log_enrich_histogram")

    # --- Score vs WT distance: experimental ---
    plot_score_vs_wt_distance(
        r1_df, r2_df,
        score_col="log_enrich",
        ylabel="Experimental Log Enrichment",
        ylim=(-2, 10),
        out_dir=args.out_dir,
        out_stem="score_vs_wt_distance_experimental",
        highlight_variants={"ProteinGuided": ["fmif-1041", "fmif-1016"]},
    )
    print("Saved score_vs_wt_distance_experimental_{fmif,esm3}")

    # --- Score vs WT distance: predictor ---
    plot_score_vs_wt_distance(
        r1_df, r2_df,
        score_col="log_prob",
        ylabel="Predicted Log Probability of Being Active",
        ylim=(-0.05, 1.05),
        out_dir=args.out_dir,
        out_stem="score_vs_wt_distance_log_prob",
    )
    print("Saved score_vs_wt_distance_log_prob_{fmif,esm3}")

    print(f"\nAll figures saved to {args.out_dir}")


if __name__ == "__main__":
    main()
