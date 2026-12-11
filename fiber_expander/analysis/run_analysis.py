"""
run_analysis.py
===============
Entry-point: run sweep, build 4-panel figure, and save to disk.

Usage
-----
    python -m fiber_expander.analysis.run_analysis
or
    python fiber_expander/analysis/run_analysis.py
"""

import sys
import os
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib
matplotlib.use("Agg")   # non-interactive backend for headless generation
import matplotlib.pyplot as plt

from fiber_expander.core import FiberExpanderEngine, CFG
from fiber_expander.analysis.plots import FiberExpanderPlotter


def main() -> None:
    print("=" * 60)
    print("  Fiber End-Cap Beam Expander -- Analysis")
    print("=" * 60)

    eng = FiberExpanderEngine(CFG)

    # --- Parameter sweep
    print("\n[1/3] Running NCF length sweep ...")
    sw = eng.sweep()
    print(f"      x_opt = {sw.x_opt*1e3:.2f} mm  |  "
          f"w_opt = {sw.w_opt*1e6:.2f} um  |  "
          f"theta_opt = {math.degrees(sw.theta_opt):.4f} deg")

    # --- Fixed propagation at x_opt
    print(f"\n[2/3] Propagating at x_opt = {sw.x_opt*1e3:.2f} mm ...")
    res = eng.propagate(
        ncf_length=sw.x_opt,
        air_length=CFG.air_length_fixed,
    )
    print(f"      w_facet   = {res.w_facet*1e6:.4f} um")
    print(f"      R_facet   = {res.R_facet*1e3:.4f} mm")
    print(f"      theta_FF  = {math.degrees(res.theta_FF):.4f} deg")
    print(f"      RL        = {res.return_loss_dB:.2f} dB")
    print(f"      safety_ok = {res.safety_ok}")

    # --- Build and save figure
    print("\n[3/3] Building 4-panel figure ...")
    plotter = FiberExpanderPlotter(res, sw, CFG)
    fig = plotter.build_figure(figsize=(16, 11))

    out_path = os.path.join(
        os.path.dirname(__file__), "..", "..",
        "beam_expander_analysis.png"
    )
    out_path = os.path.normpath(out_path)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"      Saved: {out_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
