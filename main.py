#!/usr/bin/env python3
"""
main.py
=======
Single entry-point for the SMF-28 -> NCF -> Air fiber end-cap
beam expander simulation.

Steps performed
---------------
1. Run parameter sweep over NCF lengths x in [0.1, 5.0] mm
2. Find optimal x_opt (maximum w_facet under safety constraint)
3. Propagate at x_opt (full profile + air zone)
4. Print Executive Summary comparison table
5. Build and save 4-panel Matplotlib figure

Usage
-----
    python main.py [--show] [--out PATH] [--ncf-mm FLOAT]

Arguments
---------
    --show          Display the figure interactively (requires display)
    --out PATH      Output PNG path  (default: beam_expander_analysis.png)
    --ncf-mm FLOAT  Override NCF length [mm] instead of using x_opt
    --no-plots      Skip figure generation (console report only)
    --run-tests     Run the pytest suite before analysis and exit

Wave-optics (Gaussian *and* non-Gaussian beams) + animation
    --beam SPEC     gaussian (default) | lp11 | hg:M,N | lg:P,L | supergauss[:N]
    --offset-um F   lateral offset of the launched beam [um]
    --tilt-mrad F   tilt of the launched beam inside the glass [mrad]
    --animate PATH  simulate the full field and write an animation (.gif/.mp4)
    --wave          wave-optics simulation + console summary (no animation)
    --boundary B    NCF side wall: reflect (default) | absorb | none
    --air-mm F      air length after the facet [mm]   (default 3.0)
    --frames N      number of animation frames       (default 120)
"""

from __future__ import annotations

import argparse
import math
import os
import sys

# Make the package importable when run from the project root
sys.path.insert(0, os.path.dirname(__file__))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SMF-28 -> NCF -> Air fiber end-cap beam expander simulation"
    )
    p.add_argument("--show",      action="store_true",
                   help="Show the figure interactively")
    p.add_argument("--out",       default="beam_expander_analysis.png",
                   metavar="PATH", help="Output PNG path")
    p.add_argument("--ncf-mm",    type=float, default=None,
                   metavar="FLOAT",
                   help="Fix NCF length [mm] instead of using sweep x_opt")
    p.add_argument("--no-plots",  action="store_true",
                   help="Skip figure generation")
    p.add_argument("--run-tests", action="store_true",
                   help="Run pytest suite and exit")
    p.add_argument("--beam", default="gaussian", metavar="SPEC",
                   help="launch beam: gaussian | lp11 | hg:M,N | lg:P,L | supergauss[:N]")
    p.add_argument("--offset-um", type=float, default=0.0, metavar="FLOAT")
    p.add_argument("--tilt-mrad", type=float, default=0.0, metavar="FLOAT")
    p.add_argument("--animate", nargs="?", const="beam_propagation.gif", default=None,
                   metavar="PATH", help="write an animation (.gif or .mp4)")
    p.add_argument("--wave", action="store_true",
                   help="run the wave-optics simulation and print its summary")
    p.add_argument("--boundary", choices=("reflect", "absorb", "none"),
                   default="reflect", help="NCF side-wall model")
    p.add_argument("--air-mm", type=float, default=None, metavar="FLOAT",
                   help="air length after the facet [mm]")
    p.add_argument("--frames", type=int, default=120, metavar="N",
                   help="animation frames")
    return p.parse_args()


def run_tests() -> int:
    """Run pytest and return exit code."""
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "pytest",
         "fiber_expander/tests/test_physics.py", "-v", "--tb=short"],
        cwd=os.path.dirname(__file__) or ".",
    )
    return result.returncode


def main() -> None:
    args = parse_args()

    if args.run_tests:
        print("Running pytest suite ...")
        code = run_tests()
        sys.exit(code)

    # ------------------------------------------------------------------
    # Imports (after path setup)
    # ------------------------------------------------------------------
    import matplotlib
    if args.no_plots or not args.show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from fiber_expander.core import FiberExpanderEngine, CFG
    from fiber_expander.analysis.report import print_executive_summary
    from fiber_expander.analysis.plots import FiberExpanderPlotter

    eng = FiberExpanderEngine(CFG)

    # ------------------------------------------------------------------
    # Step 1: Parameter sweep
    # ------------------------------------------------------------------
    print("\n[1/4] Running NCF length sweep  "
          f"(x = {CFG.sweep_x_min*1e3:.1f} .. {CFG.sweep_x_max*1e3:.1f} mm, "
          f"step = {CFG.sweep_x_step*1e3:.2f} mm) ...")
    sw = eng.sweep()
    print(f"      x_opt     = {sw.x_opt*1e3:.2f} mm")
    print(f"      w_opt     = {sw.w_opt*1e6:.3f} µm")
    print(f"      theta_opt = {math.degrees(sw.theta_opt):.4f} deg")
    print(f"      Safe configs: {sw.safe_flags.sum()} / {len(sw.safe_flags)}")

    # ------------------------------------------------------------------
    # Step 2: Choose NCF length and propagate
    # ------------------------------------------------------------------
    if args.ncf_mm is not None:
        x_chosen = args.ncf_mm * 1e-3
        print(f"\n[2/4] Propagating at user-specified x = {args.ncf_mm:.2f} mm ...")
    else:
        x_chosen = sw.x_opt
        print(f"\n[2/4] Propagating at x_opt = {x_chosen*1e3:.2f} mm ...")

    res_ncf = eng.propagate(ncf_length=x_chosen, air_length=CFG.air_length_fixed)
    res_smf = eng.propagate(ncf_length=0.0,      air_length=CFG.air_length_fixed)

    # ------------------------------------------------------------------
    # Step 3: Executive Summary
    # ------------------------------------------------------------------
    print("\n[3/4] Executive Summary:")
    print_executive_summary(res_smf, res_ncf, sw, CFG)

    # ------------------------------------------------------------------
    # Step 4: Figure
    # ------------------------------------------------------------------
    if args.no_plots:
        print("[4/4] Plot generation skipped (--no-plots).")
    else:
        print("[4/4] Building 4-panel figure ...")
        plotter = FiberExpanderPlotter(res_ncf, sw, CFG)
        fig = plotter.build_figure(figsize=(16, 11))

        out_path = os.path.abspath(args.out)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"      Saved -> {out_path}")

        if args.show:
            plt.show()
        else:
            plt.close(fig)

    # ------------------------------------------------------------------
    # Step 5 (optional): wave optics for any beam + animation
    # ------------------------------------------------------------------
    if args.wave or args.animate:
        from fiber_expander.core import BeamSpec, simulate
        from fiber_expander.analysis.report import print_wave_summary

        spec = BeamSpec.parse(args.beam, offset_x=args.offset_um * 1e-6,
                              tilt_x=args.tilt_mrad * 1e-3)
        air = CFG.air_length_fixed if args.air_mm is None else args.air_mm * 1e-3
        print(f"\n[5] Wave-optics simulation: {spec.label}, NCF x = "
              f"{x_chosen*1e3:.2f} mm, air {air*1e3:.1f} mm, wall = {args.boundary} ...")
        wres = simulate(CFG, spec, ncf_length=x_chosen, air_length=air,
                        n_frames=max(args.frames * 2, 60), boundary=args.boundary,
                        n_images=args.frames)
        print_wave_summary(wres, res_ncf)

        if args.animate:
            from fiber_expander.analysis.animate import build_animation, save_animation
            out = os.path.abspath(args.animate)
            print(f"      Rendering {len(wres.img_index)} frames -> {out} ...")
            anim = build_animation(wres, abcd=res_ncf)
            save_animation(anim, out)
            print(f"      Saved -> {out}")

    print("\nSimulation complete.")


if __name__ == "__main__":
    main()
