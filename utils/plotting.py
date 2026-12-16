"""Publication-grade (IEEE / ICASSP) live plotting utilities for CEGIS-Dispatch.

Saves vector `.pdf` (for direct LaTeX `\\includegraphics`) and 300-DPI `.png` figures into
`<results_run_dir>/plots/`, updating live after every outer CEGIS iteration.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

# Ensure Matplotlib has a writable config/cache directory in restricted environments.
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "cegis_mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# IEEE / ICASSP single-column (3.5 in) and double-column (7.16 in) publication widths.
IEEE_SINGLE_COL_FIGSIZE: tuple[float, float] = (3.5, 2.45)
IEEE_DOUBLE_COL_FIGSIZE: tuple[float, float] = (7.16, 2.55)

# Colorblind-safe Okabe-Ito palette tuned for both color PDF and grayscale print.
COLOR_OPTIMAL = "#222222"
COLOR_INCUMBENT = "#0072B2"  # Blue
COLOR_ACCEPTED = "#009E73"   # Bluish green
COLOR_REJECTED = "#D55E00"   # Vermilion
COLOR_TRAIN = "#7F7F7F"      # Neutral gray

OKABE_ITO_CYCLE: list[str] = [
    "#0072B2",  # Blue (primary / Ours)
    "#E69F00",  # Orange
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#D55E00",  # Vermilion
    "#56B4E9",  # Sky blue
    "#7F7F7F",  # Gray
    "#F0E442",  # Yellow
]
LINESTYLE_CYCLE: list[str] = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]
MARKER_CYCLE: list[str] = ["o", "s", "^", "D", "v", "P", "X", "*"]
HATCH_CYCLE: list[str] = ["", "//", "\\\\", "..", "xx", "++"]


def apply_ieee_style() -> None:
    """Apply clean IEEE / ICASSP typography and axes defaults."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.7,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "lines.linewidth": 1.35,
            "lines.markersize": 4.2,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,  # TrueType fonts embedded cleanly for IEEE PDF eXpress
            "ps.fonttype": 42,
        }
    )


def compute_optimal_mean_makespan(instances: list[dict[str, Any]]) -> Optional[float]:
    """Compute mean reference optimal makespan `C*` across a dataset split."""
    ubs: list[float] = []
    for inst in instances:
        ub = inst.get("upper_bound")
        if ub is None:
            ub = inst.get("makespan")
        if ub is not None:
            ubs.append(float(ub))
    if not ubs:
        return None
    return sum(ubs) / len(ubs)


def _atomic_savefig(fig: plt.Figure, out_path: Path, dpi: int = 300) -> Path:
    """Save figure atomically via temp file so live viewers never read a half-written file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp{out_path.suffix}")
    fig.savefig(tmp_path, dpi=dpi)
    os.replace(tmp_path, out_path)
    return out_path


class ExperimentPlotter:
    """Tracks per-iteration CEGIS metrics and updates publication-ready plots live."""

    def __init__(
        self,
        out_dir: str | Path,
        val_opt_makespan: Optional[float] = None,
        train_opt_makespan: Optional[float] = None,
        baseline_makespans: Optional[dict[str, float]] = None,
        baseline_gaps: Optional[dict[str, float]] = None,
        title_suffix: str = "",
        run_stem: str = "",
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.val_opt_makespan = val_opt_makespan
        self.train_opt_makespan = train_opt_makespan
        self.baseline_makespans: dict[str, float] = dict(baseline_makespans or {})
        self.baseline_gaps: dict[str, float] = dict(baseline_gaps or {})
        self.title_suffix = title_suffix
        self.run_stem = run_stem

        self.iterations: list[int] = []
        self.val_makespans: list[float] = []
        self.train_makespans: list[float] = []
        self.incumbent_val_makespans: list[float] = []
        self.val_gaps: list[float] = []
        self.train_gaps: list[float] = []
        self.incumbent_val_gaps: list[float] = []
        self.accepted_flags: list[bool] = []
        self.cex_provided_flags: list[bool] = []
        self.cex_refreshed_flags: list[bool] = []
        self._best_val_cmax: float = float("inf")
        self._best_val_gap: float = float("inf")

        self.makespan_pdf_path: Path = self._make_path("makespan_convergence.pdf")
        self.makespan_png_path: Path = self._make_path("makespan_convergence.png")
        self.gap_pdf_path: Path = self._make_path("gap_convergence.pdf")
        self.gap_png_path: Path = self._make_path("gap_convergence.png")

    def _make_path(self, filename: str) -> Path:
        if self.run_stem:
            return self.out_dir / f"{self.run_stem}_{filename}"
        return self.out_dir / filename

    def record_iteration(
        self,
        ce_iter: int,
        train_makespan: float,
        val_makespan: float,
        train_gap: float,
        val_gap: float,
        accepted: bool,
        cex_provided: bool = False,
        cex_refreshed: bool = False,
    ) -> tuple[Path, Path]:
        """Append one evaluated CE iteration and immediately re-render live plots."""
        self.iterations.append(int(ce_iter))
        self.train_makespans.append(float(train_makespan))
        self.val_makespans.append(float(val_makespan))
        self.train_gaps.append(float(train_gap))
        self.val_gaps.append(float(val_gap))
        self.accepted_flags.append(bool(accepted))
        self.cex_provided_flags.append(bool(cex_provided))
        self.cex_refreshed_flags.append(bool(cex_refreshed))

        if accepted or self._best_val_cmax == float("inf"):
            self._best_val_cmax = min(self._best_val_cmax, float(val_makespan))
            self._best_val_gap = min(self._best_val_gap, float(val_gap))
        self.incumbent_val_makespans.append(self._best_val_cmax)
        self.incumbent_val_gaps.append(self._best_val_gap)

        pdf_p, png_p = self.render_makespan_plot()
        self.render_gap_diff_plot()
        return pdf_p, png_p

    def render_makespan_plot(self) -> tuple[Path, Path]:
        """Render the IEEE/ICASSP 2D makespan trajectory vs. optimal `C*` & rule baselines (PDF + PNG)."""
        apply_ieee_style()
        has_baselines = bool(self.baseline_makespans)
        figsize = (4.2, 2.8) if has_baselines else IEEE_SINGLE_COL_FIGSIZE
        fig, ax = plt.subplots(figsize=figsize)

        iters = np.asarray(self.iterations, dtype=int)
        val_c = np.asarray(self.val_makespans, dtype=float)
        train_c = np.asarray(self.train_makespans, dtype=float)
        inc_c = np.asarray(self.incumbent_val_makespans, dtype=float)
        acc = np.asarray(self.accepted_flags, dtype=bool)

        # 1. Optimal reference makespan horizontal line.
        if self.val_opt_makespan is not None:
            ax.axhline(
                self.val_opt_makespan,
                color=COLOR_OPTIMAL,
                linestyle="--",
                linewidth=1.15,
                zorder=2,
                label=rf"Optimal $C^*$ ({self.val_opt_makespan:.1f})",
            )

        # Determine core y-range from policy + optimal + competitive baselines so weak off-scale rules
        # (e.g. SPT / LWKR with >60% gap) don't squash the competitive region near Optimal C*.
        sorted_baselines = sorted(self.baseline_makespans.items(), key=lambda kv: kv[1])
        core_vals = list(val_c) + list(train_c) + list(inc_c)
        if self.val_opt_makespan is not None:
            core_vals.append(self.val_opt_makespan)
        for _, bv in sorted_baselines[:2]:
            core_vals.append(float(bv))
        core_lo = min(core_vals) if core_vals else 0.0
        core_hi = max(core_vals) if core_vals else 100.0
        core_span = max(core_hi - core_lo, 10.0)
        offscale_cutoff = core_hi + 0.65 * core_span

        # 2. Rule-based baseline reference lines (drawn in-frame if within clean scale, else noted).
        baseline_colors = ["#CC79A7", "#E69F00", "#56B4E9", "#8C564B", "#9467BD", "#7F7F7F"]
        baseline_styles = ["-.", (0, (3, 1, 1, 1)), (0, (5, 2)), ":", (0, (2, 1)), "--"]
        in_frame_bvals: list[float] = []
        offscale_notes: list[str] = []
        for b_idx, (b_name, b_val) in enumerate(sorted_baselines):
            fv = float(b_val)
            if fv > offscale_cutoff and len(sorted_baselines) > 2:
                offscale_notes.append(f"{b_name}={fv:.1f}")
                continue
            in_frame_bvals.append(fv)
            ax.axhline(
                fv,
                color=baseline_colors[b_idx % len(baseline_colors)],
                linestyle=baseline_styles[b_idx % len(baseline_styles)],
                linewidth=1.0,
                alpha=0.88,
                zorder=2,
                label=f"{b_name} ({fv:.1f})",
            )

        # 3. Train mean makespan (subtle dotted reference).
        if len(iters) > 0:
            ax.plot(
                iters,
                train_c,
                color=COLOR_TRAIN,
                linestyle=":",
                linewidth=1.0,
                alpha=0.85,
                zorder=2,
                label="Train Policy",
            )

            # 4. Best incumbent trajectory on validation.
            ax.plot(
                iters,
                inc_c,
                color=COLOR_INCUMBENT,
                linestyle="-",
                linewidth=1.65,
                zorder=4,
                label="Incumbent (Val)",
            )

            # 5. Per-iteration accepted vs. rejected candidate markers (Val).
            if acc.any():
                ax.scatter(
                    iters[acc],
                    val_c[acc],
                    color=COLOR_ACCEPTED,
                    edgecolor="white",
                    linewidths=0.45,
                    marker="o",
                    s=26,
                    zorder=6,
                    label="Accepted (Val)",
                )
            if (~acc).any():
                ax.scatter(
                    iters[~acc],
                    val_c[~acc],
                    color=COLOR_REJECTED,
                    marker="x",
                    s=24,
                    linewidths=1.05,
                    zorder=5,
                    label="Rejected (Val)",
                )

            # 6. Counterexample-provided vertical markers (exact CE iterations where CEX hints were injected).
            cex_p = (
                np.asarray(self.cex_provided_flags, dtype=bool)
                if len(self.cex_provided_flags) == len(iters)
                else np.zeros(len(iters), dtype=bool)
            )
            cex_r = (
                np.asarray(self.cex_refreshed_flags, dtype=bool)
                if len(self.cex_refreshed_flags) == len(iters)
                else np.zeros(len(iters), dtype=bool)
            )
            if cex_p.any():
                for idx_x, x_ce in enumerate(iters[cex_p]):
                    ax.axvline(
                        int(x_ce),
                        color="#9467BD",
                        linestyle="--",
                        linewidth=0.95,
                        alpha=0.72,
                        zorder=1,
                    )
                ax.scatter(
                    iters[cex_p],
                    np.full(int(cex_p.sum()), 0.025),
                    transform=ax.get_xaxis_transform(),
                    color="#9467BD",
                    edgecolor="white",
                    linewidths=0.4,
                    marker="^",
                    s=34,
                    zorder=7,
                    label="CEX Provided",
                )
            if cex_r.any():
                for x_ce in iters[cex_r]:
                    ax.axvline(
                        int(x_ce),
                        color="#CC79A7",
                        linestyle=":",
                        linewidth=0.8,
                        alpha=0.55,
                        zorder=1,
                    )
                ax.scatter(
                    iters[cex_r],
                    np.full(int(cex_r.sum()), 0.025),
                    transform=ax.get_xaxis_transform(),
                    facecolor="white",
                    edgecolor="#CC79A7",
                    linewidths=0.95,
                    marker="^",
                    s=28,
                    zorder=7,
                    label="CEX Refresh",
                )

        ax.set_xlabel("CEGIS Iteration")
        ax.set_ylabel(r"Mean Makespan ($C_{\max}$)")
        title = "Policy Makespan vs. Optimal"
        if self.title_suffix:
            title = f"{title} ({self.title_suffix})"
        if self.val_gaps:
            best_gap_pct = min(self.val_gaps) * 100.0
            title = f"{title} (Best Val Gap: {best_gap_pct:.2f}%)"

        # Integer x-axis ticks cleanly spaced.
        if len(iters) <= 10:
            ax.set_xticks(list(range(1, max(int(iters[-1]), 1) + 1)) if len(iters) else [1])
        else:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=8))

        # Tight y-limits with clean breathing room above and below Optimal C*.
        y_vals = list(val_c) + list(train_c) + list(inc_c) + in_frame_bvals
        if self.val_opt_makespan is not None:
            y_vals.append(self.val_opt_makespan)
        if y_vals:
            y_lo, y_hi = min(y_vals), max(y_vals)
            span = max(y_hi - y_lo, 10.0)
            ax.set_ylim(y_lo - 0.08 * span, y_hi + (0.14 if offscale_notes else 0.09) * span)

        if offscale_notes:
            ax.text(
                0.99,
                0.97,
                "Off-scale: " + ", ".join(offscale_notes),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=6.3,
                color="#555555",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#DDDDDD", alpha=0.9),
            )

        # Clean IEEE spines (hide top & right).
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        handles, _ = ax.get_legend_handles_labels()
        ncol = 3 if len(handles) <= 9 else 4
        n_rows = max(1, math.ceil(len(handles) / max(ncol, 1)))
        ax.set_title(title, pad=10 + 11.5 * n_rows, fontsize=8.4)

        # Place legend cleanly above axes so it never overlaps any data point or reference line.
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=ncol,
            frameon=False,
            fontsize=6.2 if len(handles) > 6 else 6.6,
            handlelength=1.4,
            handletextpad=0.35,
            columnspacing=0.75,
            borderpad=0.0,
        )

        pdf_out = _atomic_savefig(fig, self.makespan_pdf_path, dpi=300)
        png_out = _atomic_savefig(fig, self.makespan_png_path, dpi=300)
        plt.close(fig)
        return pdf_out, png_out

    def render_gap_diff_plot(self) -> tuple[Path, Path]:
        """Render 2-panel IEEE figure: (left) Mean Optimality Gap %, (right) Mean Diff from Optimal (C_max - C*)."""
        apply_ieee_style()
        fig, (ax_gap, ax_diff) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_FIGSIZE[0], 2.75))

        iters = np.asarray(self.iterations, dtype=int)
        val_g = np.asarray(self.val_gaps, dtype=float) * 100.0
        train_g = np.asarray(self.train_gaps, dtype=float) * 100.0
        inc_g = (
            np.asarray(self.incumbent_val_gaps, dtype=float) * 100.0
            if len(self.incumbent_val_gaps) == len(iters)
            else np.minimum.accumulate(val_g)
        )
        acc = np.asarray(self.accepted_flags, dtype=bool)

        opt_val = float(self.val_opt_makespan) if self.val_opt_makespan is not None else 0.0
        opt_tr = float(self.train_opt_makespan) if self.train_opt_makespan is not None else opt_val
        val_d = np.asarray(self.val_makespans, dtype=float) - opt_val
        train_d = np.asarray(self.train_makespans, dtype=float) - opt_tr
        inc_d = np.asarray(self.incumbent_val_makespans, dtype=float) - opt_val

        bl_gaps_pct = {k: float(v) * 100.0 for k, v in self.baseline_gaps.items()}
        bl_diffs = (
            {k: float(v) - opt_val for k, v in self.baseline_makespans.items()}
            if self.val_opt_makespan is not None
            else {}
        )

        def _draw_panel(
            ax: plt.Axes,
            y_val: np.ndarray,
            y_train: np.ndarray,
            y_inc: np.ndarray,
            bl_map: dict[str, float],
            ylabel: str,
            unit_suffix: str,
            panel_title: str,
        ) -> None:
            ax.axhline(0.0, color=COLOR_OPTIMAL, linestyle="--", linewidth=1.1, zorder=2, label="Optimal (0)")
            sorted_bl = sorted(bl_map.items(), key=lambda kv: kv[1])
            core = list(y_val) + list(y_train) + list(y_inc) + [0.0] + [bv for _, bv in sorted_bl[:2]]
            c_lo, c_hi = (min(core), max(core)) if core else (0.0, 10.0)
            cutoff = c_hi + 0.65 * max(c_hi - c_lo, 5.0)

            bl_colors = ["#CC79A7", "#E69F00", "#56B4E9", "#8C564B", "#9467BD", "#7F7F7F"]
            bl_styles = ["-.", (0, (3, 1, 1, 1)), (0, (5, 2)), ":", (0, (2, 1)), "--"]
            in_frame: list[float] = []
            offscale: list[str] = []
            for bi, (bn, bv) in enumerate(sorted_bl):
                if bv > cutoff and len(sorted_bl) > 2:
                    offscale.append(f"{bn}={bv:.1f}{unit_suffix}")
                    continue
                in_frame.append(bv)
                ax.axhline(
                    bv,
                    color=bl_colors[bi % len(bl_colors)],
                    linestyle=bl_styles[bi % len(bl_styles)],
                    linewidth=0.95,
                    alpha=0.88,
                    zorder=2,
                    label=f"{bn} ({bv:.1f}{unit_suffix})",
                )
            if len(iters) > 0:
                ax.plot(iters, y_train, color=COLOR_TRAIN, linestyle=":", linewidth=1.0, alpha=0.85, zorder=2, label="Train")
                ax.plot(iters, y_inc, color=COLOR_INCUMBENT, linestyle="-", linewidth=1.55, zorder=4, label="Incumbent (Val)")
                if acc.any():
                    ax.scatter(iters[acc], y_val[acc], color=COLOR_ACCEPTED, edgecolor="white", linewidths=0.45, marker="o", s=24, zorder=6, label="Accepted")
                if (~acc).any():
                    ax.scatter(iters[~acc], y_val[~acc], color=COLOR_REJECTED, marker="x", s=22, linewidths=1.0, zorder=5, label="Rejected")
                cex_p = (
                    np.asarray(self.cex_provided_flags, dtype=bool)
                    if len(self.cex_provided_flags) == len(iters)
                    else np.zeros(len(iters), dtype=bool)
                )
                cex_r = (
                    np.asarray(self.cex_refreshed_flags, dtype=bool)
                    if len(self.cex_refreshed_flags) == len(iters)
                    else np.zeros(len(iters), dtype=bool)
                )
                if cex_p.any():
                    for x_ce in iters[cex_p]:
                        ax.axvline(int(x_ce), color="#9467BD", linestyle="--", linewidth=0.9, alpha=0.72, zorder=1)
                    ax.scatter(
                        iters[cex_p],
                        np.full(int(cex_p.sum()), 0.025),
                        transform=ax.get_xaxis_transform(),
                        color="#9467BD",
                        edgecolor="white",
                        linewidths=0.4,
                        marker="^",
                        s=30,
                        zorder=7,
                        label="CEX Provided",
                    )
                if cex_r.any():
                    for x_ce in iters[cex_r]:
                        ax.axvline(int(x_ce), color="#CC79A7", linestyle=":", linewidth=0.75, alpha=0.55, zorder=1)
                    ax.scatter(
                        iters[cex_r],
                        np.full(int(cex_r.sum()), 0.025),
                        transform=ax.get_xaxis_transform(),
                        facecolor="white",
                        edgecolor="#CC79A7",
                        linewidths=0.9,
                        marker="^",
                        s=24,
                        zorder=7,
                        label="CEX Refresh",
                    )
            ax.set_xlabel("CEGIS Iteration")
            ax.set_ylabel(ylabel)
            ax.set_title(panel_title, fontsize=8.3, pad=6)
            if len(iters) <= 10:
                ax.set_xticks(list(range(1, max(int(iters[-1]), 1) + 1)) if len(iters) else [1])
            else:
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=8))
            yv = list(y_val) + list(y_train) + list(y_inc) + in_frame + [0.0]
            if yv:
                lo, hi = min(yv), max(yv)
                sp = max(hi - lo, 2.0)
                ax.set_ylim(lo - 0.08 * sp, hi + (0.16 if offscale else 0.10) * sp)
            if offscale:
                ax.text(
                    0.98, 0.97, "Off-scale: " + ", ".join(offscale),
                    transform=ax.transAxes, ha="right", va="top", fontsize=6.0, color="#555555",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#DDDDDD", alpha=0.9),
                )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        best_g_str = f" (Best: {float(np.min(val_g)):.2f}%)" if len(val_g) else ""
        best_d_str = f" (Best: +{float(np.min(val_d)):.1f})" if len(val_d) else ""
        _draw_panel(ax_gap, val_g, train_g, inc_g, bl_gaps_pct, "Mean Optimality Gap (%)", "%", f"Relative Gap %{best_g_str}")
        _draw_panel(ax_diff, val_d, train_d, inc_d, bl_diffs, r"Mean Makespan Diff ($\overline{C_{\max} - C^*}$)", "", f"Mean Diff from Optimal{best_d_str}")

        handles, labels = ax_gap.get_legend_handles_labels()
        # Strip numeric values in shared legend labels so both panels share one clean legend.
        clean_labels = [lbl.split(" (")[0] if lbl not in ("Incumbent (Val)", "Optimal (0)") else lbl for lbl in labels]
        fig.legend(
            handles, clean_labels,
            loc="upper center", bbox_to_anchor=(0.5, 1.03),
            ncol=min(len(handles), 5), frameon=False, fontsize=6.6,
            handlelength=1.4, columnspacing=0.9,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
        pdf_out = _atomic_savefig(fig, self.gap_pdf_path, dpi=300)
        png_out = _atomic_savefig(fig, self.gap_png_path, dpi=300)
        plt.close(fig)
        return pdf_out, png_out


def render_benchmark_convergence_plot(
    records: list[dict[str, Any]],
    out_dir: str | Path,
    stem: str = "taillard_test_convergence",
    bks_makespan: Optional[float] = None,
    baseline_makespans: Optional[dict[str, float]] = None,
    benchmark_title: str = "Taillard1993 Held-Out Test",
    run_stem: str = "",
) -> tuple[Path, Path]:
    """Render live IEEE/ICASSP 2D makespan trajectory across accepted policies on a held-out test set.

    Mirrors `ExperimentPlotter.render_makespan_plot` so validation and held-out test (e.g., Taillard1993)
    figures can be placed side-by-side directly in an ICASSP/IEEE paper.
    """
    apply_ieee_style()
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{run_stem}_" if run_stem else ""
    pdf_path = out_path_dir / f"{prefix}{stem}.pdf"
    png_path = out_path_dir / f"{prefix}{stem}.png"

    baselines = dict(baseline_makespans or {})
    has_baselines = bool(baselines)
    figsize = (4.2, 2.8) if has_baselines else IEEE_SINGLE_COL_FIGSIZE
    fig, ax = plt.subplots(figsize=figsize)

    p_idxs = np.asarray([int(r["policy_idx"]) for r in records], dtype=int)
    ce_iters = [int(r["ce_iter"]) for r in records]
    cmax_vals = np.asarray([float(r["mean_makespan"]) for r in records], dtype=float)
    gap_vals = np.asarray([float(r["mean_gap_ub"]) for r in records], dtype=float)
    best_so_far = np.minimum.accumulate(cmax_vals) if len(cmax_vals) else cmax_vals

    # 1. Optimal / BKS reference horizontal line.
    if bks_makespan is not None:
        ax.axhline(
            float(bks_makespan),
            color=COLOR_OPTIMAL,
            linestyle="--",
            linewidth=1.15,
            zorder=2,
            label=rf"BKS $C^*$ ({float(bks_makespan):.1f})",
        )

    # 2. Rule-based baseline reference lines (with identical off-scale protection).
    sorted_baselines = sorted(baselines.items(), key=lambda kv: kv[1])
    core_vals = list(cmax_vals) + list(best_so_far)
    if bks_makespan is not None:
        core_vals.append(float(bks_makespan))
    for _, bv in sorted_baselines[:2]:
        core_vals.append(float(bv))
    core_lo = min(core_vals) if core_vals else 0.0
    core_hi = max(core_vals) if core_vals else 100.0
    core_span = max(core_hi - core_lo, 10.0)
    offscale_cutoff = core_hi + 0.65 * core_span

    baseline_colors = ["#CC79A7", "#E69F00", "#56B4E9", "#8C564B", "#9467BD", "#7F7F7F"]
    baseline_styles = ["-.", (0, (3, 1, 1, 1)), (0, (5, 2)), ":", (0, (2, 1)), "--"]
    in_frame_bvals: list[float] = []
    offscale_notes: list[str] = []
    for b_idx, (b_name, b_val) in enumerate(sorted_baselines):
        fv = float(b_val)
        if fv > offscale_cutoff and len(sorted_baselines) > 2:
            offscale_notes.append(f"{b_name}={fv:.1f}")
            continue
        in_frame_bvals.append(fv)
        ax.axhline(
            fv,
            color=baseline_colors[b_idx % len(baseline_colors)],
            linestyle=baseline_styles[b_idx % len(baseline_styles)],
            linewidth=1.0,
            alpha=0.88,
            zorder=2,
            label=f"{b_name} ({fv:.1f})",
        )

    # 3. Accepted policy trajectory & best-so-far envelope on held-out test set.
    if len(p_idxs) > 0:
        ax.plot(
            p_idxs,
            cmax_vals,
            color=COLOR_INCUMBENT,
            linestyle="-",
            linewidth=1.5,
            zorder=4,
            label="Accepted Policy (Test)",
        )
        if len(p_idxs) > 1 and not np.allclose(best_so_far, cmax_vals):
            ax.plot(
                p_idxs,
                best_so_far,
                color=COLOR_ACCEPTED,
                linestyle=":",
                linewidth=1.2,
                alpha=0.9,
                zorder=3,
                label="Best Test So Far",
            )
        ax.scatter(
            p_idxs,
            cmax_vals,
            color=COLOR_ACCEPTED,
            edgecolor="white",
            linewidths=0.45,
            marker="o",
            s=28,
            zorder=6,
        )

    ax.set_xlabel("Accepted Policy # (CE Iteration)")
    ax.set_ylabel(r"Mean Makespan ($C_{\max}$)")
    title = f"Zero-Shot Test Makespan ({benchmark_title})"
    if len(gap_vals) > 0:
        best_gap_pct = float(np.min(gap_vals)) * 100.0
        latest_gap_pct = float(gap_vals[-1]) * 100.0
        if len(gap_vals) == 1:
            title = f"{title} (Gap: {latest_gap_pct:.2f}%)"
        else:
            title = f"{title} (Best: {best_gap_pct:.2f}%, Latest: {latest_gap_pct:.2f}%)"

    if len(p_idxs) <= 10 and len(p_idxs) > 0:
        ax.set_xticks(p_idxs.tolist())
        ax.set_xticklabels([f"P{p}\n(CE{ce})" for p, ce in zip(p_idxs.tolist(), ce_iters)], fontsize=6.6)
    elif len(p_idxs) > 0:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=8))

    y_vals = list(cmax_vals) + list(best_so_far) + in_frame_bvals
    if bks_makespan is not None:
        y_vals.append(float(bks_makespan))
    if y_vals:
        y_lo, y_hi = min(y_vals), max(y_vals)
        span = max(y_hi - y_lo, 10.0)
        ax.set_ylim(y_lo - 0.08 * span, y_hi + (0.14 if offscale_notes else 0.09) * span)

    if offscale_notes:
        ax.text(
            0.99,
            0.97,
            "Off-scale: " + ", ".join(offscale_notes),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.3,
            color="#555555",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#DDDDDD", alpha=0.9),
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, _ = ax.get_legend_handles_labels()
    ncol = 3 if len(handles) <= 9 else 4
    n_rows = max(1, math.ceil(len(handles) / max(ncol, 1)))
    ax.set_title(title, pad=10 + 11.5 * n_rows, fontsize=8.2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=ncol,
        frameon=False,
        fontsize=6.2 if len(handles) > 6 else 6.6,
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=0.75,
        borderpad=0.0,
    )

    pdf_out = _atomic_savefig(fig, pdf_path, dpi=300)
    png_out = _atomic_savefig(fig, png_path, dpi=300)
    plt.close(fig)
    return pdf_out, png_out


def render_benchmark_gap_diff_plot(
    records: list[dict[str, Any]],
    out_dir: str | Path,
    stem: str = "taillard_test_gap_convergence",
    baseline_gaps: Optional[dict[str, float]] = None,
    baseline_makespan_diffs: Optional[dict[str, float]] = None,
    benchmark_title: str = "Taillard1993 Held-Out Test",
    run_stem: str = "",
) -> tuple[Path, Path]:
    """Render 2-panel IEEE figure for held-out test convergence: Gap (%) and Mean Diff (C_max - C*)."""
    apply_ieee_style()
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{run_stem}_" if run_stem else ""
    pdf_path = out_path_dir / f"{prefix}{stem}.pdf"
    png_path = out_path_dir / f"{prefix}{stem}.png"

    fig, (ax_gap, ax_diff) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_FIGSIZE[0], 2.75))

    p_idxs = np.asarray([int(r["policy_idx"]) for r in records], dtype=int)
    ce_iters = [int(r["ce_iter"]) for r in records]
    gap_vals = np.asarray([float(r["mean_gap_ub"]) * 100.0 for r in records], dtype=float)
    diff_vals = np.asarray(
        [
            float(r.get("mean_makespan_diff", float(r["mean_makespan"]) - float(r["mean_bks"])))
            for r in records
        ],
        dtype=float,
    )
    bl_g = {k: float(v) * 100.0 for k, v in (baseline_gaps or {}).items()}
    bl_d = {k: float(v) for k, v in (baseline_makespan_diffs or {}).items()}

    def _draw_test_panel(
        ax: plt.Axes,
        vals: np.ndarray,
        bl_map: dict[str, float],
        ylabel: str,
        unit_suffix: str,
        panel_title: str,
    ) -> None:
        best_env = np.minimum.accumulate(vals) if len(vals) else vals
        ax.axhline(0.0, color=COLOR_OPTIMAL, linestyle="--", linewidth=1.1, zorder=2, label="BKS (0)")
        sorted_bl = sorted(bl_map.items(), key=lambda kv: kv[1])
        core = list(vals) + [0.0] + [bv for _, bv in sorted_bl[:2]]
        c_lo, c_hi = (min(core), max(core)) if core else (0.0, 10.0)
        cutoff = c_hi + 0.65 * max(c_hi - c_lo, 5.0)
        bl_colors = ["#CC79A7", "#E69F00", "#56B4E9", "#8C564B", "#9467BD", "#7F7F7F"]
        bl_styles = ["-.", (0, (3, 1, 1, 1)), (0, (5, 2)), ":", (0, (2, 1)), "--"]
        in_frame: list[float] = []
        offscale: list[str] = []
        for bi, (bn, bv) in enumerate(sorted_bl):
            if bv > cutoff and len(sorted_bl) > 2:
                offscale.append(f"{bn}={bv:.1f}{unit_suffix}")
                continue
            in_frame.append(bv)
            ax.axhline(
                bv,
                color=bl_colors[bi % len(bl_colors)],
                linestyle=bl_styles[bi % len(bl_styles)],
                linewidth=0.95,
                alpha=0.88,
                zorder=2,
                label=f"{bn}",
            )
        if len(p_idxs) > 0:
            ax.plot(p_idxs, vals, color=COLOR_INCUMBENT, linestyle="-", linewidth=1.5, zorder=4, label="Accepted Policy")
            if len(p_idxs) > 1 and not np.allclose(best_env, vals):
                ax.plot(p_idxs, best_env, color=COLOR_ACCEPTED, linestyle=":", linewidth=1.2, zorder=3, label="Best So Far")
            ax.scatter(p_idxs, vals, color=COLOR_ACCEPTED, edgecolor="white", linewidths=0.45, marker="o", s=26, zorder=6)
        ax.set_xlabel("Accepted Policy # (CE Iteration)")
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title, fontsize=8.1, pad=6)
        if 0 < len(p_idxs) <= 10:
            ax.set_xticks(p_idxs.tolist())
            ax.set_xticklabels([f"P{p}\n(CE{ce})" for p, ce in zip(p_idxs.tolist(), ce_iters)], fontsize=6.4)
        elif len(p_idxs) > 0:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=8))
        yv = list(vals) + in_frame + [0.0]
        if yv:
            lo, hi = min(yv), max(yv)
            sp = max(hi - lo, 2.0)
            ax.set_ylim(lo - 0.08 * sp, hi + (0.16 if offscale else 0.10) * sp)
        if offscale:
            ax.text(
                0.98, 0.97, "Off-scale: " + ", ".join(offscale),
                transform=ax.transAxes, ha="right", va="top", fontsize=6.0, color="#555555",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#DDDDDD", alpha=0.9),
            )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    bg_s = f" (Best: {float(np.min(gap_vals)):.2f}%)" if len(gap_vals) else ""
    bd_s = f" (Best: +{float(np.min(diff_vals)):.1f})" if len(diff_vals) else ""
    _draw_test_panel(ax_gap, gap_vals, bl_g, "Mean Optimality Gap (%)", "%", f"{benchmark_title}: Gap %{bg_s}")
    _draw_test_panel(ax_diff, diff_vals, bl_d, r"Mean Makespan Diff ($\overline{C_{\max} - C^*}$)", "", f"{benchmark_title}: Mean Diff{bd_s}")

    handles, labels = ax_gap.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.03),
        ncol=min(len(handles), 6), frameon=False, fontsize=6.6,
        handlelength=1.4, columnspacing=0.9,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    pdf_out = _atomic_savefig(fig, pdf_path, dpi=300)
    png_out = _atomic_savefig(fig, png_path, dpi=300)
    plt.close(fig)
    return pdf_out, png_out


# ---------------------------------------------------------------------------
# Evaluation & Paper Figures (evaluate.py -> <policy_dir>/eval/plots/)
# ---------------------------------------------------------------------------


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = _atomic_savefig(fig, out_dir / f"{stem}.pdf", dpi=300)
    png_p = _atomic_savefig(fig, out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)
    return pdf_p, png_p


def _method_style(idx: int, is_primary: bool) -> tuple[str, str, str, str]:
    color = OKABE_ITO_CYCLE[0] if is_primary else OKABE_ITO_CYCLE[(idx % (len(OKABE_ITO_CYCLE) - 1)) + 1]
    ls = "-" if is_primary else LINESTYLE_CYCLE[(idx % (len(LINESTYLE_CYCLE) - 1)) + 1]
    mk = "o" if is_primary else MARKER_CYCLE[(idx % (len(MARKER_CYCLE) - 1)) + 1]
    hatch = "" if is_primary else HATCH_CYCLE[(idx % (len(HATCH_CYCLE) - 1)) + 1]
    return color, ls, mk, hatch


def plot_benchmark_gap_bars(
    summaries_by_ds: dict[str, dict[str, Any]],
    method_order: list[str],
    primary_method: str,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Grouped bar chart of mean optimality gap (%) across evaluated datasets."""
    apply_ieee_style()
    ds_names = list(summaries_by_ds.keys())
    n_ds = len(ds_names)
    n_m = len(method_order)
    figsize = IEEE_DOUBLE_COL_FIGSIZE if n_ds > 5 else (3.5, 2.55)
    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(n_ds, dtype=float)
    total_w = 0.78
    bar_w = total_w / max(n_m, 1)

    non_primary_idx = 0
    for m_idx, method in enumerate(method_order):
        is_p = method == primary_method
        style_i = 0 if is_p else non_primary_idx
        if not is_p:
            non_primary_idx += 1
        color, _, _, hatch = _method_style(style_i, is_p)

        vals = [
            summaries_by_ds[ds][method].mean_gap_ub * 100.0 if method in summaries_by_ds[ds] else 0.0
            for ds in ds_names
        ]
        offsets = x - total_w / 2.0 + (m_idx + 0.5) * bar_w
        ax.bar(
            offsets,
            vals,
            width=bar_w * 0.92,
            color=color,
            edgecolor="#222222" if is_p else "white",
            linewidth=0.6 if is_p else 0.35,
            hatch=hatch,
            alpha=0.95 if is_p else 0.85,
            label=method,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [d.replace("_", " ") for d in ds_names],
        rotation=22 if n_ds > 5 else 12,
        ha="right" if n_ds > 5 else "center",
    )
    ncol = min(n_m, 6 if n_ds > 5 else 3)
    n_rows = max(1, math.ceil(n_m / max(ncol, 1)))
    ax.set_ylabel("Mean Optimality Gap (%)")
    ax.set_title("Benchmark Optimality Gap Comparison", pad=12 + 13 * n_rows, fontsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=ncol,
        frameon=False,
        fontsize=6.8,
        handlelength=1.4,
        columnspacing=0.9,
    )
    return _save_dual(fig, Path(out_dir), "gap_by_benchmark")


def plot_benchmark_makespan_diff_bars(
    summaries_by_ds: dict[str, dict[str, Any]],
    method_order: list[str],
    primary_method: str,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Grouped bar chart of mean absolute makespan difference (C_max - C*) across datasets."""
    apply_ieee_style()
    ds_names = list(summaries_by_ds.keys())
    n_ds = len(ds_names)
    n_m = len(method_order)
    figsize = IEEE_DOUBLE_COL_FIGSIZE if n_ds > 5 else (3.5, 2.55)
    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(n_ds, dtype=float)
    total_w = 0.78
    bar_w = total_w / max(n_m, 1)

    non_primary_idx = 0
    for m_idx, method in enumerate(method_order):
        is_p = method == primary_method
        style_i = 0 if is_p else non_primary_idx
        if not is_p:
            non_primary_idx += 1
        color, _, _, hatch = _method_style(style_i, is_p)

        vals = [
            float(summaries_by_ds[ds][method].mean_makespan_diff) if method in summaries_by_ds[ds] else 0.0
            for ds in ds_names
        ]
        offsets = x - total_w / 2.0 + (m_idx + 0.5) * bar_w
        ax.bar(
            offsets,
            vals,
            width=bar_w * 0.92,
            color=color,
            edgecolor="#222222" if is_p else "white",
            linewidth=0.6 if is_p else 0.35,
            hatch=hatch,
            alpha=0.95 if is_p else 0.85,
            label=method,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [d.replace("_", " ") for d in ds_names],
        rotation=22 if n_ds > 5 else 12,
        ha="right" if n_ds > 5 else "center",
    )
    ncol = min(n_m, 6 if n_ds > 5 else 3)
    n_rows = max(1, math.ceil(n_m / max(ncol, 1)))
    ax.set_ylabel(r"Mean Makespan Diff ($\overline{C_{\max} - C^*}$)")
    ax.set_title("Benchmark Mean Makespan Difference from Optimal", pad=12 + 13 * n_rows, fontsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=ncol,
        frameon=False,
        fontsize=6.8,
        handlelength=1.4,
        columnspacing=0.9,
    )
    return _save_dual(fig, Path(out_dir), "makespan_diff_by_benchmark")


def plot_gap_ecdf(
    all_rows: list[Any],
    method_order: list[str],
    primary_method: str,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Empirical CDF (performance profile): fraction of instances solved within <= tau% of BKS."""
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=IEEE_SINGLE_COL_FIGSIZE)

    by_method: dict[str, list[float]] = {m: [] for m in method_order}
    for r in all_rows:
        if r.method in by_method:
            by_method[r.method].append(float(r.gap_ub) * 100.0)

    all_g = [g for gs in by_method.values() for g in gs]
    x_max = float(np.percentile(all_g, 96)) if all_g else 30.0
    x_max = max(min(math.ceil(x_max / 5.0) * 5.0, 60.0), 10.0) if all_g else 30.0

    non_primary_idx = 0
    for method in method_order:
        gs = sorted(by_method.get(method, []))
        if not gs:
            continue
        is_p = method == primary_method
        style_i = 0 if is_p else non_primary_idx
        if not is_p:
            non_primary_idx += 1
        color, ls, _, _ = _method_style(style_i, is_p)

        xs = np.asarray([0.0] + gs + [max(x_max, gs[-1])], dtype=float)
        ys = np.asarray([0.0] + [(i + 1) / len(gs) for i in range(len(gs))] + [1.0], dtype=float)
        ax.step(
            xs,
            ys,
            where="post",
            color=color,
            linestyle=ls,
            linewidth=1.75 if is_p else 1.2,
            zorder=5 if is_p else 3,
            label=f"{method} ({np.mean(gs):.1f}%)",
        )

    n_plotted = sum(1 for m in method_order if by_method.get(m))
    ncol = 2
    n_rows = max(1, math.ceil(n_plotted / ncol))
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel(r"Optimality Gap Threshold $\tau$ (%)")
    ax.set_ylabel(r"Fraction of Instances ($\mathrm{Gap} \leq \tau$)")
    ax.set_title("Performance Profile (Empirical CDF)", pad=12 + 12 * n_rows, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=ncol,
        frameon=False,
        fontsize=6.5,
        handlelength=1.5,
        columnspacing=0.8,
    )
    return _save_dual(fig, Path(out_dir), "gap_ecdf")


def plot_makespan_parity(
    primary_rows: list[Any],
    primary_label: str,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Per-instance parity scatter (C_policy vs. Optimal/BKS C*) color-coded by dataset."""
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.7))

    if not primary_rows:
        return _save_dual(fig, Path(out_dir), "parity_makespan")

    ds_order: list[str] = []
    for r in primary_rows:
        if r.dataset not in ds_order:
            ds_order.append(r.dataset)

    all_ub = np.asarray([r.upper_bound for r in primary_rows], dtype=float)
    all_c = np.asarray([r.makespan for r in primary_rows], dtype=float)
    lo = max(float(min(all_ub.min(), all_c.min())) * 0.9, 1.0)
    hi = float(max(all_ub.max(), all_c.max())) * 1.08
    use_log = (hi / max(lo, 1.0)) > 4.0

    # Optimal y=x diagonal and +10% / +20% guide lines.
    grid = np.geomspace(lo, hi, 100) if use_log else np.linspace(lo, hi, 100)
    ax.plot(grid, grid, color=COLOR_OPTIMAL, linestyle="--", linewidth=1.0, label=r"$C_{\max} = C^*$", zorder=2)
    ax.plot(grid, 1.10 * grid, color="#BBBBBB", linestyle=":", linewidth=0.8, label="+10% / +20%", zorder=1)
    ax.plot(grid, 1.20 * grid, color="#BBBBBB", linestyle=":", linewidth=0.8, zorder=1)

    for idx, ds in enumerate(ds_order):
        sub = [r for r in primary_rows if r.dataset == ds]
        color = OKABE_ITO_CYCLE[idx % len(OKABE_ITO_CYCLE)]
        marker = MARKER_CYCLE[idx % len(MARKER_CYCLE)]
        ax.scatter(
            [r.upper_bound for r in sub],
            [r.makespan for r in sub],
            color=color,
            marker=marker,
            s=18,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.25,
            label=ds.replace("_", " "),
            zorder=4,
        )

    if use_log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Optimal / BKS Makespan ($C^*$)")
    ax.set_ylabel(r"Policy Makespan ($C_{\max}$)")
    mean_g = float(np.mean([r.gap_ub for r in primary_rows])) * 100.0
    ax.set_title(f"{primary_label} Parity (Mean Gap: {mean_g:.2f}%)", pad=5, fontsize=8.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    n_leg = len(ds_order) + 2
    ax.legend(
        loc="upper left",
        ncol=2 if n_leg > 6 else 1,
        fontsize=5.8 if n_leg > 6 else 6.4,
        handletextpad=0.3,
        columnspacing=0.6,
        borderpad=0.28,
    )
    return _save_dual(fig, Path(out_dir), "parity_makespan")


def plot_size_generalization(
    all_rows: list[Any],
    method_order: list[str],
    primary_method: str,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Mean optimality gap (%) across problem scales (J * M operations) for zero-shot generalization."""
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=IEEE_SINGLE_COL_FIGSIZE)

    by_ops: dict[int, dict[str, list[float]]] = {}
    ops_labels: dict[int, set[str]] = {}
    for r in all_rows:
        by_ops.setdefault(r.ops, {}).setdefault(r.method, []).append(float(r.gap_ub) * 100.0)
        ops_labels.setdefault(r.ops, set()).add(f"{r.J}x{r.M}")

    sorted_ops = sorted(by_ops.keys())
    if not sorted_ops:
        return _save_dual(fig, Path(out_dir), "size_generalization")

    non_primary_idx = 0
    for method in method_order:
        is_p = method == primary_method
        style_i = 0 if is_p else non_primary_idx
        if not is_p:
            non_primary_idx += 1
        color, ls, mk, _ = _method_style(style_i, is_p)

        xs = [op for op in sorted_ops if method in by_ops[op]]
        ys = [float(np.mean(by_ops[op][method])) for op in xs]
        if not xs:
            continue
        ax.plot(
            xs,
            ys,
            color=color,
            linestyle=ls,
            marker=mk,
            markersize=4.5 if is_p else 3.6,
            linewidth=1.7 if is_p else 1.15,
            zorder=5 if is_p else 3,
            label=method,
        )

    if len(sorted_ops) > 1 and (max(sorted_ops) / max(min(sorted_ops), 1)) > 4.0:
        ax.set_xscale("log")
    ncol = min(len(method_order), 3)
    n_rows = max(1, math.ceil(len(method_order) / max(ncol, 1)))
    ax.set_xlabel(r"Problem Scale ($J \times M$ Operations)")
    ax.set_ylabel("Mean Optimality Gap (%)")
    ax.set_title("Zero-Shot Size Generalization", pad=12 + 13 * n_rows, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=ncol,
        frameon=False,
        fontsize=6.6,
        handlelength=1.4,
        columnspacing=0.8,
    )
    return _save_dual(fig, Path(out_dir), "size_generalization")


def plot_moe_routing_map(
    model: Any,
    expert_usage_by_ds: dict[str, dict[str, float]],
    observed_C: Optional[np.ndarray],
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Generate BOTH horizontal (1x2) and vertical (2x1) `NamedGatedMoE` routing maps
    with large, single-column-readable fonts.

    Saves:
      - `moe_routing_map.{pdf,png}` (horizontal 1x2 side-by-side, large fonts for single-column placement)
      - `moe_routing_map_vertical.{pdf,png}` (vertical 2x1 stacked, large fonts)
    """
    import torch
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    apply_ieee_style()
    out_path = Path(out_dir)

    expert_names: list[str] = list(model.expert_names)
    K = len(expert_names)
    colors = [OKABE_ITO_CYCLE[i % len(OKABE_ITO_CYCLE)] for i in range(K)]
    cmap = ListedColormap(colors)

    # Precompute 2D gate decision grid over progress (x) and load_ratio (y).
    medians = (
        np.median(observed_C, axis=0)
        if (observed_C is not None and len(observed_C) > 0)
        else np.array([0.5, 0.25, 0.75, 1.0, 0.0], dtype=np.float32)
    )
    n_grid = 180
    prog_g = np.linspace(0.0, 1.0, n_grid, dtype=np.float32)
    lr_g = np.linspace(0.0, 1.0, n_grid, dtype=np.float32)
    PP, LL = np.meshgrid(prog_g, lr_g)
    C_grid = np.tile(medians.astype(np.float32), (n_grid * n_grid, 1))
    C_grid[:, 0] = PP.ravel()  # progress
    C_grid[:, 2] = LL.ravel()  # load_ratio

    dev = next(model.buffers()).device
    with torch.no_grad():
        pi_grid = model.gate(torch.from_numpy(C_grid).to(dev)).detach().cpu().numpy()
    Z = pi_grid.argmax(axis=-1).reshape(n_grid, n_grid)

    ds_display = {"ta": "Taillard", "dmu": "DMU"}
    ds_names = [ds for ds, u in expert_usage_by_ds.items() if u]
    y_pos = np.arange(len(ds_names), dtype=float)

    def _render(layout: str, stem: str) -> tuple[Path, Path]:
        is_horiz = layout == "horizontal"
        if is_horiz:
            fig, (ax_map, ax_bar) = plt.subplots(
                1, 2, figsize=(6.5, 2.95), gridspec_kw={"width_ratios": [1.05, 1.15]}
            )
            title_fs, label_fs, tick_fs, bar_fs, leg_fs = 14.0, 13.0, 12.0, 10.5, 11.5
        else:
            fig, (ax_map, ax_bar) = plt.subplots(
                2, 1, figsize=(4.2, 4.9), gridspec_kw={"height_ratios": [1.7, 0.85]}
            )
            title_fs, label_fs, tick_fs, bar_fs, leg_fs = 11.5, 10.5, 9.5, 9.0, 9.5

        ax_map.imshow(
            Z,
            origin="lower",
            extent=[0.0, 1.0, 0.0, 1.0],
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=max(K - 1, 1),
            alpha=0.84,
            interpolation="nearest",
        )
        if len(np.unique(Z)) > 1:
            ax_map.contour(
                PP,
                LL,
                Z,
                levels=np.arange(0.5, K - 0.5, 1.0),
                colors="#222222",
                linewidths=1.2,
            )
        ax_map.set_xlabel("Schedule Progress" if is_horiz else "Schedule Progress (progress)", fontsize=label_fs)
        ax_map.set_ylabel("Bottleneck Ratio" if is_horiz else "Bottleneck Ratio (load_ratio)", fontsize=label_fs)
        ax_map.set_title("(a) Gate Decision Regions", pad=6, fontsize=title_fs)
        ax_map.tick_params(axis="both", labelsize=tick_fs)
        ax_map.grid(False)

        left = np.zeros(len(ds_names), dtype=float)
        for k, ename in enumerate(expert_names):
            widths = np.asarray([expert_usage_by_ds[ds].get(ename, 0.0) * 100.0 for ds in ds_names])
            ax_bar.barh(
                y_pos,
                widths,
                left=left,
                height=0.58,
                color=colors[k],
                edgecolor="white",
                linewidth=0.7,
                alpha=0.90,
                label=ename,
            )
            for yi, (l_val, w_val) in enumerate(zip(left, widths)):
                if w_val >= 12.0:
                    txt_col = "white" if k in (0, 2) else "#111111"
                    ax_bar.text(
                        l_val + w_val / 2.0,
                        yi,
                        f"{w_val:.0f}%" if is_horiz else f"{w_val:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=bar_fs,
                        fontweight="bold",
                        color=txt_col,
                    )
            left += widths

        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels([ds_display.get(d.lower(), d.replace("_", " ")) for d in ds_names], fontsize=tick_fs)
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0.0, 100.0)
        ax_bar.set_xlabel("Decisions Routed (%)", fontsize=label_fs)
        ax_bar.set_title("(b) Empirical Expert Usage", pad=6, fontsize=title_fs)
        ax_bar.tick_params(axis="x", labelsize=tick_fs)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.set_axisbelow(True)

        handles = [
            Patch(facecolor=colors[k], edgecolor="#222222", linewidth=0.6, label=ename)
            for k, ename in enumerate(expert_names)
        ]
        if is_horiz:
            fig.tight_layout(w_pad=1.2, rect=[0.0, 0.14, 1.0, 1.0])
            fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.12),
                ncol=min(K, 4),
                frameon=True,
                framealpha=0.95,
                fontsize=leg_fs,
                columnspacing=1.0,
                handlelength=1.4,
                handletextpad=0.45,
            )
        else:
            fig.tight_layout(h_pad=1.2, rect=[0.0, 0.10, 1.0, 1.0])
            fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.085),
                ncol=2 if K > 2 else K,
                frameon=True,
                framealpha=0.95,
                fontsize=leg_fs,
                columnspacing=1.4,
                handlelength=1.6,
            )
        return _save_dual(fig, out_path, stem)

    horiz_paths = _render("horizontal", "moe_routing_map")
    _render("vertical", "moe_routing_map_vertical")
    return horiz_paths

