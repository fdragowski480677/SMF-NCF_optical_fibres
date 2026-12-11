"""
plots.py
========
Matplotlib visualization module for the SMF-28 -> NCF -> Air beam expander.

Generates the 4-panel figure specified in <visualizations> of
simulation_spec.xml v1.0.

Usage
-----
    from fiber_expander.analysis.plots import FiberExpanderPlotter
    from fiber_expander.core import FiberExpanderEngine, CFG

    eng = FiberExpanderEngine(CFG)
    sw  = eng.sweep()
    res = eng.propagate(ncf_length=sw.x_opt, air_length=3e-3)
    plotter = FiberExpanderPlotter(res, sw, CFG)
    fig = plotter.build_figure()
    fig.savefig("beam_expander_analysis.png", dpi=150)
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fiber_expander.core import (
    CFG, SimConfig,
    FiberExpanderEngine,
    PropagationResult, SweepResult,
    far_field_divergence, peak_intensity,
)

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------

_DARK_BG    = "#0d1117"
_PANEL_BG   = "#161b22"
_GRID_COLOR = "#30363d"
_TEXT_COLOR = "#e6edf3"

_COLOR_NCF  = "#58a6ff"   # blue  – NCF beam profile
_COLOR_SMF  = "#f78166"   # red   – SMF reference profile
_COLOR_AIR  = "#3fb950"   # green – air zone
_COLOR_OPT  = "#ffa657"   # orange – optimal NCF length marker
_COLOR_SAFE = "#ff7b72"   # red dashed – safety limit
_COLOR_THETA= "#bc8cff"   # purple – far-field divergence

_FONT_FAMILY = "DejaVu Sans"


def _apply_dark_style() -> None:
    """Apply a premium dark theme to all matplotlib elements."""
    plt.rcParams.update({
        "figure.facecolor":     _DARK_BG,
        "axes.facecolor":       _PANEL_BG,
        "axes.edgecolor":       _GRID_COLOR,
        "axes.labelcolor":      _TEXT_COLOR,
        "axes.titlecolor":      _TEXT_COLOR,
        "axes.grid":            True,
        "grid.alpha":           0.35,
        "grid.color":           _GRID_COLOR,
        "xtick.color":          _TEXT_COLOR,
        "ytick.color":          _TEXT_COLOR,
        "text.color":           _TEXT_COLOR,
        "legend.facecolor":     "#21262d",
        "legend.edgecolor":     _GRID_COLOR,
        "legend.labelcolor":    _TEXT_COLOR,
        "font.family":          _FONT_FAMILY,
        "font.size":            9,
        "axes.titlesize":       10,
        "axes.labelsize":       9,
        "lines.linewidth":      1.8,
        "figure.dpi":           120,
    })


# ---------------------------------------------------------------------------
# Main plotter class
# ---------------------------------------------------------------------------

class FiberExpanderPlotter:
    """
    Builds the 4-panel analysis figure for the fiber end-cap beam expander.

    Parameters
    ----------
    result : PropagationResult
        Propagation result for the *optimal* (or chosen) NCF length.
    sweep  : SweepResult
        Full sweep over NCF lengths.
    cfg    : SimConfig
        Simulation configuration used for both result and sweep.
    """

    def __init__(
        self,
        result: PropagationResult,
        sweep:  SweepResult,
        cfg:    SimConfig = CFG,
    ) -> None:
        self.result = result
        self.sweep  = sweep
        self.cfg    = cfg
        _apply_dark_style()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_figure(self, figsize: tuple = (16, 11)) -> plt.Figure:
        """
        Build and return the complete 4-panel figure.

        Layout
        ------
            [Plot 1: w(z) profile]    [Plot 2: I_peak(z) log]
            [Plot 3: I(r) at facet]   [Plot 4: Sweep w_facet & return loss]
        """
        fig = plt.figure(figsize=figsize, facecolor=_DARK_BG)
        fig.suptitle(
            "Fiber End-Cap Beam Expander  —  SMF-28 → NCF → Air  "
            f"(λ = {self.cfg.lambda_0*1e9:.0f} nm,  "
            f"x_opt = {self.result.ncf_length*1e3:.2f} mm)",
            fontsize=13, fontweight="bold", color=_TEXT_COLOR, y=0.985,
        )

        gs = gridspec.GridSpec(
            2, 2,
            figure=fig,
            hspace=0.38,
            wspace=0.32,
            left=0.07, right=0.96,
            top=0.94, bottom=0.07,
        )

        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, 0])
        ax4 = fig.add_subplot(gs[1, 1])

        self._plot1_beam_profile(ax1)
        self._plot2_peak_intensity(ax2)
        self._plot3_transverse_profile(ax3)
        self._plot4_sweep(ax4)

        return fig

    # ------------------------------------------------------------------
    # Plot 1: Beam Profile w(z)
    # ------------------------------------------------------------------

    def _plot1_beam_profile(self, ax: plt.Axes) -> None:
        """
        Plot 1 — Beam radius w(z) along the propagation axis.

        Features:
        - Direct SMF exit into air (reference, waist on the facet)
        - SMF+NCF actual beam (NCF glass → air)
        - Vertical dashed lines at splice (z=0) and exit facet (z=x_ncf)
        - NCF cladding physical boundary (safety limit line)
        """
        res = self.result
        cfg = self.cfg
        x   = res.ncf_length

        z_ncf_mm  = res.ncf_zone.z * 1e3           # [mm]
        z_air_mm  = res.air_zone.z * 1e3           # [mm]
        w_ncf_um  = res.ncf_zone.w * 1e6           # [um]
        w_air_um  = res.air_zone.w * 1e6           # [um]

        # Reference: the SMF mode leaving the fibre directly into air
        z_smf_mm  = res.smf_zone.z * 1e3
        w_smf_um  = res.smf_zone.w * 1e6

        # --- Beam profile: NCF zone (glass)
        ax.plot(z_ncf_mm, w_ncf_um,  color=_COLOR_NCF,
                label=f"SMF+NCF (x={x*1e3:.2f} mm)", zorder=4)
        ax.plot(z_ncf_mm, -w_ncf_um, color=_COLOR_NCF, zorder=4)  # mirror

        # --- Beam profile: Air zone
        ax.plot(z_air_mm, w_air_um,  color=_COLOR_AIR,
                label="Air propagation", zorder=4)
        ax.plot(z_air_mm, -w_air_um, color=_COLOR_AIR, zorder=4)

        # --- Reference: direct SMF exit into air (same facet position)
        ax.plot(z_smf_mm, w_smf_um,  color=_COLOR_SMF, linestyle="--",
                alpha=0.75, label="Direct SMF exit (no NCF)", zorder=3)
        ax.plot(z_smf_mm, -w_smf_um, color=_COLOR_SMF, linestyle="--",
                alpha=0.75, zorder=3)

        # --- Vertical markers
        z_splice_mm = 0.0
        z_facet_mm  = x * 1e3
        ax.axvline(z_splice_mm, color="#8b949e", linestyle=":", linewidth=1.2,
                   label="SMF-NCF splice  (z=0)")
        ax.axvline(z_facet_mm,  color=_COLOR_OPT, linestyle=":", linewidth=1.2,
                   label=f"NCF-Air facet  (z={z_facet_mm:.2f} mm)")

        # --- Safety limit (NCF cladding aperture)
        w_limit_um = cfg.ncf.safety_factor * cfg.ncf.R * 1e6
        ax.axhline( w_limit_um, color=_COLOR_SAFE, linestyle="--",
                    linewidth=1.0, alpha=0.8,
                    label=f"Safety limit (0.8·R_NCF = {w_limit_um:.0f} µm)")
        ax.axhline(-w_limit_um, color=_COLOR_SAFE, linestyle="--",
                    linewidth=1.0, alpha=0.8)

        # --- NCF full cladding boundary (thin)
        ax.axhline( cfg.ncf.R * 1e6, color="#8b949e", linestyle="-.",
                    linewidth=0.7, alpha=0.5)
        ax.axhline(-cfg.ncf.R * 1e6, color="#8b949e", linestyle="-.",
                    linewidth=0.7, alpha=0.5)

        # Fill NCF glass zone background
        ax.axvspan(z_splice_mm, z_facet_mm, alpha=0.07,
                   color=_COLOR_NCF, zorder=1)

        ax.set_xlabel("Distance z  [mm]")
        ax.set_ylabel("Beam Radius w(z)  [µm]")
        ax.set_title("Plot 1  —  Beam Profile Evolution w(z)")
        ax.legend(fontsize=7.5, loc="upper left")
        y_top = 1.12 * max(float(np.max(w_air_um)), float(np.max(w_smf_um)),
                           cfg.ncf.R * 1e6 * 1.15)
        ax.set_ylim(-y_top, y_top)

        # Annotation: expansion ratio
        ax.annotate(
            f"Expansion ×{res.expansion_ratio:.1f}",
            xy=(z_facet_mm, res.w_facet * 1e6),
            xytext=(z_facet_mm + 0.2, res.w_facet * 1e6 * 0.7),
            color=_COLOR_NCF, fontsize=8, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=_COLOR_NCF, lw=1.0),
        )

    # ------------------------------------------------------------------
    # Plot 2: Peak Intensity I_peak(z)
    # ------------------------------------------------------------------

    def _plot2_peak_intensity(self, ax: plt.Axes) -> None:
        """
        Plot 2 — Peak on-axis intensity along z (log scale, MW/cm²).
        Highlights intensity reduction factor at exit facet.
        """
        res = self.result
        cfg = self.cfg

        # Conversion: W/m^2 -> MW/cm^2  ( /1e10 )
        to_MW_cm2 = 1.0 / 1e10

        z_ncf_mm  = res.ncf_zone.z * 1e3
        z_air_mm  = res.air_zone.z * 1e3
        I_ncf     = res.ncf_zone.I * to_MW_cm2
        I_air     = res.air_zone.I * to_MW_cm2

        # SMF reference intensity
        z_smf_mm  = res.smf_zone.z * 1e3
        I_smf     = res.smf_zone.I * to_MW_cm2

        ax.semilogy(z_ncf_mm, I_ncf, color=_COLOR_NCF,
                    label=f"SMF+NCF (x={res.ncf_length*1e3:.2f} mm)", zorder=4)
        ax.semilogy(z_air_mm, I_air, color=_COLOR_AIR,
                    label="Air propagation", zorder=4)
        ax.semilogy(z_smf_mm, I_smf, color=_COLOR_SMF,
                    linestyle="--", alpha=0.75,
                    label="Direct SMF exit (no NCF)", zorder=3)

        ax.axvline(res.ncf_length * 1e3, color=_COLOR_OPT,
                   linestyle=":", linewidth=1.2,
                   label=f"Facet (z={res.ncf_length*1e3:.2f} mm)")

        # Intensity at SMF waist (z=0)
        I_smf_waist = float(res.smf_zone.I[0]) * to_MW_cm2
        # Intensity at exit facet (first air point)
        I_facet = float(res.air_zone.I[0]) * to_MW_cm2
        reduction = I_facet / I_smf_waist

        ax.annotate(
            f"LIDT protection:\nI_facet/I_0 = {reduction:.2e}\n({10*math.log10(reduction):.1f} dB)",
            xy=(res.ncf_zone.z[-1] * 1e3, I_facet),
            xytext=(res.ncf_zone.z[-1] * 1e3 + 0.15,
                    I_facet * 5),
            color=_COLOR_OPT, fontsize=7.5,
            arrowprops=dict(arrowstyle="->", color=_COLOR_OPT, lw=0.9),
        )

        ax.set_xlabel("Distance z  [mm]")
        ax.set_ylabel("Peak Intensity  [MW/cm²]  (log scale)")
        ax.set_title("Plot 2  —  Peak Optical Intensity I_peak(z)")
        ax.legend(fontsize=7.5)

    # ------------------------------------------------------------------
    # Plot 3: Transverse intensity I(r) at exit facet
    # ------------------------------------------------------------------

    def _plot3_transverse_profile(self, ax: plt.Axes) -> None:
        """
        Plot 3 — Transverse Gaussian intensity profile I(r)/I₀
        at the exit facet for SMF direct vs SMF+NCF.
        """
        cfg = self.cfg
        res = self.result

        w_ncf = res.w_facet          # beam radius at NCF facet (in air)
        w_smf = cfg.smf.w0           # SMF mode-field radius (direct exit)

        # Radial axis: span to 3× larger radius for context
        r_max_um = max(w_ncf, w_smf) * 3.0 * 1e6
        r_um = np.linspace(0.0, r_max_um, 2000)
        r_m  = r_um * 1e-6

        I_ncf = np.exp(-2.0 * (r_m / w_ncf)**2)
        I_smf = np.exp(-2.0 * (r_m / w_smf)**2)

        ax.fill_between(r_um, I_ncf, alpha=0.15, color=_COLOR_NCF)
        ax.fill_between(r_um, I_smf, alpha=0.15, color=_COLOR_SMF)

        ax.plot(r_um, I_ncf, color=_COLOR_NCF,
                label=f"SMF+NCF  w={w_ncf*1e6:.1f} µm")
        ax.plot(r_um, I_smf, color=_COLOR_SMF, linestyle="--",
                label=f"SMF direct  w={w_smf*1e6:.1f} µm")

        # 1/e² radius markers
        for w_um, col in [(w_ncf * 1e6, _COLOR_NCF), (w_smf * 1e6, _COLOR_SMF)]:
            ax.axvline(w_um, color=col, linestyle=":", linewidth=1.0, alpha=0.7)
            ax.text(w_um + r_max_um * 0.01, 0.37,
                    f"1/e²\n{w_um:.1f} µm",
                    color=col, fontsize=7.5)

        ax.set_xlabel("Transverse Radius r  [µm]")
        ax.set_ylabel("Normalized Intensity  I(r) / I₀")
        ax.set_title("Plot 3  —  Transverse Profile at Exit Facet")
        ax.set_xlim(0, r_max_um)
        ax.set_ylim(-0.05, 1.12)
        ax.legend(fontsize=7.5)

    # ------------------------------------------------------------------
    # Plot 4: NCF Length Sweep
    # ------------------------------------------------------------------

    def _plot4_sweep(self, ax: plt.Axes) -> None:
        """
        Plot 4 — NCF sweep: w_facet and return loss vs NCF length x.
        Dual y-axes, optimal x_opt highlighted, safety truncation shown.
        """
        sw  = self.sweep
        cfg = self.cfg

        x_mm       = sw.x_arr * 1e3
        w_um       = sw.w_facets * 1e6
        rl_db      = sw.return_loss_dB
        safe       = sw.safe_flags

        # Split safe vs unsafe
        w_safe   = np.where(safe, w_um,    np.nan)
        w_unsafe = np.where(~safe, w_um,   np.nan)
        t_safe   = np.where(safe, rl_db, np.nan)
        t_unsafe = np.where(~safe, rl_db, np.nan)

        ax2 = ax.twinx()

        # w_facet axis (left)
        ax.plot(x_mm, w_safe,   color=_COLOR_NCF, linewidth=2.0,
                label="w_facet  (safe)", zorder=4)
        ax.plot(x_mm, w_unsafe, color=_COLOR_NCF, linewidth=1.0,
                linestyle="--", alpha=0.45, label="w_facet  (unsafe)", zorder=3)

        # return-loss axis (right)
        ax2.plot(x_mm, t_safe,   color=_COLOR_THETA, linewidth=2.0,
                 label="Return loss  (safe)", zorder=4)
        ax2.plot(x_mm, t_unsafe, color=_COLOR_THETA, linewidth=1.0,
                 linestyle="--", alpha=0.45, label="Return loss  (unsafe)", zorder=3)

        # Safety limit line on w_facet axis
        w_limit_um = cfg.ncf.safety_factor * cfg.ncf.R * 1e6
        ax.axhline(w_limit_um, color=_COLOR_SAFE, linestyle="--",
                   linewidth=1.2, alpha=0.8,
                   label=f"Safety limit {w_limit_um:.0f} µm")

        # Optimal NCF length marker
        x_opt_mm = sw.x_opt * 1e3
        w_opt_um = sw.w_opt * 1e6
        ax.axvline(x_opt_mm, color=_COLOR_OPT, linestyle="-",
                   linewidth=1.5, alpha=0.9, zorder=5)
        ax.scatter([x_opt_mm], [w_opt_um], color=_COLOR_OPT,
                   s=60, zorder=6, label=f"x_opt = {x_opt_mm:.2f} mm")
        ax.annotate(
            f"x_opt = {x_opt_mm:.2f} mm\nw = {w_opt_um:.1f} µm",
            xy=(x_opt_mm, w_opt_um),
            xytext=(x_opt_mm + 0.2, w_opt_um * 0.88),
            color=_COLOR_OPT, fontsize=8, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=_COLOR_OPT, lw=0.9),
        )

        # Shade unsafe region
        if not np.all(safe):
            first_unsafe = x_mm[~safe][0] if np.any(~safe) else x_mm[-1]
            ax.axvspan(first_unsafe, x_mm[-1], alpha=0.06,
                       color=_COLOR_SAFE, zorder=1)

        # Axis labels and title
        ax.set_xlabel("NCF Length x  [mm]")
        ax.set_ylabel("Exit Beam Radius w_facet  [µm]",
                      color=_COLOR_NCF)
        ax2.set_ylabel("Return loss of the facet  [dB]  (higher = better)",
                       color=_COLOR_THETA)
        ax.tick_params(axis="y", colors=_COLOR_NCF)
        ax2.tick_params(axis="y", colors=_COLOR_THETA)
        ax2.set_facecolor(_PANEL_BG)

        ax.set_title("Plot 4  —  NCF Length Sweep: w_facet & return loss vs x")

        # Combined legend
        handles_1, labels_1 = ax.get_legend_handles_labels()
        handles_2, labels_2 = ax2.get_legend_handles_labels()
        ax.legend(handles_1 + handles_2, labels_1 + labels_2,
                  fontsize=7.5, loc="upper right")
