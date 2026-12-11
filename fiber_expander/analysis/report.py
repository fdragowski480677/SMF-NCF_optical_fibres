"""
report.py
=========
Executive Summary: formatted console table comparing
  (A) Direct SMF-28 exit  vs
  (B) SMF-28 + NCF (optimal x_opt)

Printed after the sweep completes.
"""

from __future__ import annotations
import math
from fiber_expander.core import (
    CFG, SimConfig, FiberExpanderEngine,
    PropagationResult, SweepResult,
    far_field_divergence, peak_intensity,
)


_SEP  = "=" * 72
_SEP2 = "-" * 72
_COL  = 26   # label column width
_VAL  = 20   # value column width


def _row(label: str, smf_val: str, ncf_val: str, unit: str = "") -> str:
    lbl  = f"  {label:<{_COL}}"
    v1   = f"{smf_val:>{_VAL}}"
    v2   = f"{ncf_val:>{_VAL}}"
    u    = f"  {unit}" if unit else ""
    return f"{lbl}{v1}{v2}{u}"


def _fmt(v: float, fmt: str = ".4f") -> str:
    return format(v, fmt)


def print_executive_summary(
    res_smf:  PropagationResult,
    res_ncf:  PropagationResult,
    sweep:    SweepResult,
    cfg:      SimConfig = CFG,
) -> None:
    """
    Print a formatted executive-summary comparison table to stdout.

    Parameters
    ----------
    res_smf  : PropagationResult for x_NCF = 0 (direct SMF exit)
    res_ncf  : PropagationResult for x_NCF = x_opt (optimal expansion)
    sweep    : SweepResult from engine.sweep()
    cfg      : SimConfig
    """
    lam   = cfg.lambda_0
    n_air = cfg.air.n
    n_smf = cfg.smf.n
    w0    = cfg.smf.w0

    # --- Derived SMF-direct values
    theta_smf_deg = math.degrees(far_field_divergence(w0, n_air, lam))
    z_R_smf_mm    = math.pi * w0**2 * n_air / lam * 1e3
    I0_smf        = peak_intensity(w0, cfg.p_total)          # W/m^2
    R_F_ncf_air   = ((cfg.ncf.n - n_air) / (cfg.ncf.n + n_air))**2

    # --- Derived NCF-optimal values
    w_opt         = res_ncf.w_facet
    theta_ncf_deg = math.degrees(res_ncf.theta_FF)
    z_R_ncf_mm    = res_ncf.z_R_air * 1e3
    w_far_smf     = float(res_smf.air_zone.w[-1])
    w_far_ncf     = float(res_ncf.air_zone.w[-1])
    d_far_mm      = (res_ncf.air_zone.z[-1] - res_ncf.air_zone.z[0]) * 1e3
    I0_ncf        = peak_intensity(w_opt, cfg.p_total)       # W/m^2
    expansion     = w_opt / w0
    intensity_red = (w0 / w_opt)**2   # = (w0/w_opt)^2 for Gaussian

    print()
    print(_SEP)
    print("  EXECUTIVE SUMMARY  --  Fiber End-Cap Beam Expander")
    print(f"  SMF-28 + NCF (coreless) -> Air   |   lambda = {lam*1e9:.0f} nm")
    print(_SEP)
    print(f"  {'Parameter':<{_COL}}{'Direct SMF-28':>{_VAL}}{'SMF + NCF (x_opt)':>{_VAL}}  Unit")
    print(_SEP2)

    # Geometry
    print("  [ Geometry ]")
    print(_row("NCF length x",
               "0.000",
               _fmt(sweep.x_opt * 1e3),
               "mm"))
    print(_row("NCF safety OK",
               "N/A",
               str(res_ncf.safety_ok)))
    print(_row("max w in NCF",
               "N/A",
               _fmt(res_ncf.max_w_in_ncf * 1e6, ".2f"),
               f"um  (limit {cfg.ncf.safety_factor*cfg.ncf.R*1e6:.1f} um)"))
    print(_SEP2)

    # Beam at exit facet
    print("  [ Beam at Exit Facet ]")
    print(_row("Mode-field diameter (MFD)",
               _fmt(w0 * 2e6, ".2f"),
               _fmt(w_opt * 2e6, ".2f"),
               "um"))
    print(_row("Beam radius w_facet",
               _fmt(w0 * 1e6, ".4f"),
               _fmt(w_opt * 1e6, ".4f"),
               "um"))
    print(_row("Expansion ratio w/w0",
               "1.000",
               _fmt(expansion, ".2f"),
               "x"))
    print(_row("Wavefront radius R_facet",
               "inf",
               _fmt(res_ncf.R_facet * 1e3, ".4f"),
               "mm"))
    print(_SEP2)

    # Far-field
    print("  [ Far-Field Propagation ]")
    print(_row("Divergence half-angle theta_FF",
               _fmt(theta_smf_deg, ".4f"),
               _fmt(theta_ncf_deg, ".4f"),
               "deg"))
    print(_row("Divergence reduction",
               "1.00x",
               _fmt(theta_smf_deg / theta_ncf_deg, ".2f") + "x",
               ""))
    print(_row("Rayleigh range z_R (in air)",
               _fmt(z_R_smf_mm, ".4f"),
               _fmt(z_R_ncf_mm, ".4f"),
               "mm"))
    print(_row("True waist radius in air",
               _fmt(w0 * 1e6, ".4f"),
               _fmt(res_ncf.w0_air * 1e6, ".4f"),
               "um  (invariant)"))
    print(_row("Waist position vs facet",
               _fmt(0.0, ".4f"),
               _fmt(res_ncf.z_waist_air * 1e3, ".4f"),
               "mm  (<0: behind facet)"))
    print(_row(f"Beam radius {d_far_mm:.1f} mm after facet",
               _fmt(w_far_smf * 1e6, ".1f"),
               _fmt(w_far_ncf * 1e6, ".1f"),
               "um"))
    print(_SEP2)

    # Intensity
    print("  [ Intensity at Facet  (P_total = 1 W normalised) ]")
    I_smf_MW = I0_smf / 1e10
    I_ncf_MW = I0_ncf / 1e10
    print(_row("Peak intensity I_peak",
               _fmt(I_smf_MW, ".4f"),
               _fmt(I_ncf_MW, ".6f"),
               "MW/cm^2"))
    print(_row("Intensity reduction factor",
               "1.000",
               _fmt(intensity_red, ".2e"),
               f"  ({10*math.log10(intensity_red):.1f} dB)"))
    print(_SEP2)

    # Reflection / return loss
    print("  [ Reflections ]")
    print(_row("R_Fresnel  SMF->NCF",
               _fmt(0.0, ".4f"),
               _fmt(res_ncf.R_fresnel_smf_ncf * 100, ".4f"),
               "%  (same glass -> 0)"))
    print(_row("R_Fresnel  NCF->Air",
               _fmt(R_F_ncf_air * 100, ".4f"),
               _fmt(res_ncf.R_fresnel_ncf_air * 100, ".4f"),
               "%"))
    print(_row("Overlap eta_return",
               "1.0000",
               _fmt(res_ncf.eta_return, ".6f"),
               ""))
    print(_row("Return Loss",
               _fmt(-10*math.log10(R_F_ncf_air * 1.0), ".2f"),
               _fmt(res_ncf.return_loss_dB, ".2f"),
               "dB  (higher = better)"))
    print(_SEP)

    # Key takeaways
    print("  KEY TAKEAWAYS:")
    print(f"    * Beam MFD expanded from {w0*2e6:.1f} um to {w_opt*2e6:.1f} um  "
          f"({expansion:.1f}x expansion)")
    print(f"    * Far-field half-angle is unchanged ({theta_ncf_deg:.3f} deg): a flat "
          f"interface keeps the waist radius, so the NCF is an *intensity* / "
          f"back-reflection expander, not a collimator")
    print(f"    * Facet intensity reduced {1/intensity_red:.0f}x  "
          f"({10*math.log10(intensity_red):.1f} dB) -> improved LIDT safety")
    print(f"    * Return loss improved from {-10*math.log10(R_F_ncf_air):.1f} dB "
          f"to {res_ncf.return_loss_dB:.1f} dB")
    print(f"    * Optimal NCF length: x_opt = {sweep.x_opt*1e3:.2f} mm")
    print(_SEP)
    print()


def print_wave_summary(w, abcd=None) -> None:
    """Console summary of a wave-optics WaveResult (any beam shape)."""
    import numpy as np
    k_f = int(np.where(~w.in_air)[0][-1])     # last sample inside the NCF (the facet)
    print(_SEP2)
    print(f"  WAVE-OPTICS SUMMARY  --  {w.beam.label}")
    print(_SEP2)
    print(f"  grid                      {w.grid.n} x {w.grid.n}, dx = {w.grid.dx*1e6:.2f} um, "
          f"window = {w.grid.window*1e3:.2f} mm")
    print(f"  beam quality M2 (x, y)    {w.m2x:.3f}, {w.m2y:.3f}")
    print(f"  launch radius w0 (2nd mom) {w.w0_eff*1e6:.2f} um")
    print(f"  radius at facet           {w.w_eff[k_f]*1e6:.2f} um   "
          f"(wx {w.wx[k_f]*1e6:.1f}, wy {w.wy[k_f]*1e6:.1f})")
    print(f"  radius at end of air      {w.w_eff[-1]*1e6:.2f} um")
    print(f"  peak intensity facet/launch {w.I_peak[k_f]/w.I_peak[0]:.4f}")
    print(f"  facet power transmission  {w.T_facet:.5f}")
    print(f"  power lost at cladding    {w.loss_clad*100:.3f} %   (wall = {w.boundary})")
    print(f"  return loss (numerical)   {w.return_loss_dB:.2f} dB")
    if abcd is not None and w.beam.kind == "gaussian":
        print(f"  return loss (ABCD)        {abcd.return_loss_dB:.2f} dB")
        print(f"  radius at facet (ABCD)    {abcd.w_facet*1e6:.2f} um")
    if w.edge_power > 1e-3:
        print(f"  WARNING: {w.edge_power*100:.2f} % of the power reached the window "
              f"edge -- result may be affected by wrap-around")
    print(_SEP2)
