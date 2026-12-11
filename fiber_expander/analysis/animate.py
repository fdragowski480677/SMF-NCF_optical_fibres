"""
animate.py
==========
Animation of a beam travelling  SMF -> NCF -> air  (wave-optics result).

Panels
------
top      : intensity along the axis (every z column normalised to its own
           maximum, so the *shape* stays visible), glass and air drawn at
           different transverse scales; a bright line marks the current z
bottom   : transverse intensity map at the current z (the field of view
           follows the beam), beam radius w(z), peak intensity I(z)

Usage
-----
    from fiber_expander.core import simulate, BeamSpec
    from fiber_expander.analysis.animate import build_animation, save_animation
    res = simulate(beam=BeamSpec.parse("lg:0,1"))
    save_animation(build_animation(res), "beam.gif")
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation, colors, gridspec
from matplotlib.patches import Circle

from fiber_expander.core import PropagationResult
from fiber_expander.core.wave import WaveResult
from fiber_expander.analysis.plots import (
    _apply_dark_style, _DARK_BG, _PANEL_BG, _TEXT_COLOR, _GRID_COLOR,
    _COLOR_NCF, _COLOR_AIR, _COLOR_OPT, _COLOR_SAFE,
)

_CMAP = "inferno"
_GAMMA = 0.55


def _column_normalised(proj: np.ndarray) -> np.ndarray:
    return proj / np.maximum(proj.max(axis=1, keepdims=True), 1e-300)


def build_animation(
    res: WaveResult,
    abcd: Optional[PropagationResult] = None,
    figsize: tuple = (12.5, 7.4),
) -> animation.FuncAnimation:
    """
    Build the FuncAnimation for a WaveResult.  ``abcd`` (optional): the
    q-parameter result for the same NCF length, overlaid on w(z) when the
    beam is a plain Gaussian.
    """
    _apply_dark_style()
    cfg, g = res.cfg, res.grid
    x_ncf, R = res.ncf_length, cfg.ncf.R
    z, zf = res.z, res.z_facet
    um, mm = 1e6, 1e3

    fig = plt.figure(figsize=figsize, facecolor=_DARK_BG)
    fig.suptitle(
        f"SMF-28 → NCF ({x_ncf*mm:.2f} mm) → air   ·   {res.beam.label}   ·   "
        f"M² = {res.m2:.2f}   ·   λ = {cfg.lambda_0*1e9:.0f} nm",
        fontsize=12.5, fontweight="bold", color=_TEXT_COLOR, y=0.975,
    )
    stub = max(0.12 * x_ncf, 0.05e-3)
    len_g = x_ncf + stub
    len_a = res.air_length
    gs = gridspec.GridSpec(
        2, 6, figure=fig, left=0.06, right=0.965, top=0.90, bottom=0.08,
        hspace=0.38, wspace=1.1, height_ratios=[1.0, 1.15],
    )
    split = 2                                  # glass : air = 1 : 2 on screen
    ax_g = fig.add_subplot(gs[0, :split])
    ax_a = fig.add_subplot(gs[0, split:])
    ax_t = fig.add_subplot(gs[1, 0:2])
    ax_w = fig.add_subplot(gs[1, 2:4])
    ax_i = fig.add_subplot(gs[1, 4:6])

    # ---------------- axial intensity maps --------------------------------
    M = _column_normalised(res.proj)
    gl = ~res.in_air
    za, zg = z[~gl], z[gl]
    xs = g.x * um
    half_g = 1.35 * R * um
    wmax = float(np.max(res.w_eff))
    half_a = min(1.5 * wmax * um, 0.5 * g.window * um)
    norm = colors.PowerNorm(_GAMMA, vmin=0.0, vmax=1.0)

    Mg = np.vstack([np.repeat(M[:1], 6, axis=0), M[gl]])
    zg_ext = np.concatenate([np.linspace(-stub, 0, 7)[:-1], zg])
    ax_g.imshow(Mg.T, origin="lower", aspect="auto", cmap=_CMAP, norm=norm,
                extent=[zg_ext[0] * mm, zg_ext[-1] * mm, xs[0], xs[-1]],
                interpolation="bilinear")
    ax_g.set_ylim(-half_g, half_g)
    ax_g.set_xlim(-stub * mm, x_ncf * mm if x_ncf > 0 else 0.1)
    for s in (-1, 1):
        ax_g.axhline(s * R * um, color="#8b949e", ls="-", lw=1.0)
        ax_g.axhline(s * cfg.ncf.safety_factor * R * um, color=_COLOR_SAFE, ls=":", lw=0.9)
    ax_g.axvline(0, color="#8b949e", ls=":", lw=1.0)
    ax_g.text(0.02, 0.97, "SMF", transform=ax_g.transAxes, va="top",
              color="#c9d1d9", fontsize=8)
    ax_g.text(0.98, 0.97, f"NCF (r = {R*um:.1f} µm)", transform=ax_g.transAxes,
              va="top", ha="right", color="#c9d1d9", fontsize=8)
    ax_g.set_ylabel("x  [µm]")
    ax_g.set_xlabel("z  [mm]")
    ax_g.set_title("glass section (cladding: solid, 0.8·R: dotted)", fontsize=9)

    if len(za):
        ax_a.imshow(M[~gl].T, origin="lower", aspect="auto", cmap=_CMAP, norm=norm,
                    extent=[za[0] * mm, za[-1] * mm, xs[0], xs[-1]],
                    interpolation="bilinear")
        ax_a.set_xlim(zf * mm, z[-1] * mm)
    ax_a.set_ylim(-half_a, half_a)
    ax_a.axvline(zf * mm, color=_COLOR_OPT, ls=":", lw=1.2)
    ax_a.set_xlabel("z  [mm]")
    ax_a.set_title("air  (note the different transverse scale)", fontsize=9)
    ax_a.yaxis.tick_right()

    line_g = ax_g.axvline(0, color="#58e0ff", lw=1.6)
    line_a = ax_a.axvline(zf * mm, color="#58e0ff", lw=1.6)

    # ---------------- transverse image ------------------------------------
    img0 = res.images[0]
    hw0 = res.img_halfwidth[0] * um
    im_t = ax_t.imshow(img0 / max(img0.max(), 1e-300), origin="lower", cmap=_CMAP,
                       norm=norm, extent=[-hw0, hw0, -hw0, hw0], interpolation="bilinear")
    ax_t.set_xlabel("x  [µm]"); ax_t.set_ylabel("y  [µm]")
    ax_t.grid(False)
    circ_w = Circle((0, 0), 1.0, fill=False, ec="#58e0ff", lw=1.2, ls="--")
    circ_c = Circle((0, 0), R * um, fill=False, ec="#8b949e", lw=1.2)
    ax_t.add_patch(circ_w); ax_t.add_patch(circ_c)
    txt = ax_t.text(0.03, 0.97, "", transform=ax_t.transAxes, va="top", fontsize=8,
                    color="white", family="monospace",
                    bbox=dict(boxstyle="round", fc="#0d111799", ec="none"))

    # ---------------- w(z) and I(z) --------------------------------------
    zmm = z * mm
    ax_w.plot(zmm[gl], res.w_eff[gl] * um, color=_COLOR_NCF, label="wave simulation")
    ax_w.plot(zmm[~gl], res.w_eff[~gl] * um, color=_COLOR_AIR)
    if abcd is not None and res.beam.kind == "gaussian":
        za2 = np.concatenate([abcd.ncf_zone.z, abcd.air_zone.z]) * mm
        wa2 = np.concatenate([abcd.ncf_zone.w, abcd.air_zone.w]) * um
        ax_w.plot(za2, wa2, color="#ffffff", ls=":", lw=1.2, label="ABCD (Gaussian)")
    ax_w.axhline(R * um, color="#8b949e", lw=0.9)
    ax_w.axhline(cfg.ncf.safety_factor * R * um, color=_COLOR_SAFE, ls=":", lw=0.9,
                 label="0.8·R")
    ax_w.axvline(zf * mm, color=_COLOR_OPT, ls=":", lw=1.1)
    ax_w.set_xlabel("z  [mm]"); ax_w.set_ylabel("beam radius w  [µm]")
    ax_w.set_title("second-moment radius w(z)", fontsize=9)
    ax_w.legend(fontsize=7, loc="upper left")
    dot_w, = ax_w.plot([zmm[0]], [res.w_eff[0] * um], "o", color="#58e0ff", ms=7, zorder=6)

    ipk = res.I_peak / 1e10
    ax_i.semilogy(zmm[gl], ipk[gl], color=_COLOR_NCF)
    ax_i.semilogy(zmm[~gl], ipk[~gl], color=_COLOR_AIR)
    ax_i.axvline(zf * mm, color=_COLOR_OPT, ls=":", lw=1.1)
    ax_i.set_xlabel("z  [mm]"); ax_i.set_ylabel("peak intensity  [MW/cm²]")
    ax_i.set_title("peak intensity (1 W launched)", fontsize=9)
    dot_i, = ax_i.plot([zmm[0]], [ipk[0]], "o", color="#58e0ff", ms=7, zorder=6)

    # ---------------- frame update ---------------------------------------
    n_fr = len(res.img_index)

    def update(f: int):
        k = int(res.img_index[f])
        zk = z[k]
        line_g.set_xdata([min(zk, x_ncf) * mm] * 2)
        line_a.set_xdata([max(zk, zf) * mm] * 2)
        img = res.images[f]
        im_t.set_data(img / max(float(img.max()), 1e-300))
        hw = res.img_halfwidth[f] * um
        im_t.set_extent([-hw, hw, -hw, hw])
        ax_t.set_xlim(-hw, hw); ax_t.set_ylim(-hw, hw)
        circ_w.set_radius(res.w_eff[k] * um)
        circ_c.set_visible(not res.in_air[k])
        dot_w.set_data([zk * mm], [res.w_eff[k] * um])
        dot_i.set_data([zk * mm], [ipk[k]])
        where = "air" if res.in_air[k] else "NCF glass"
        txt.set_text(
            f"z = {zk*mm:6.3f} mm  ({where})\n"
            f"w = {res.w_eff[k]*um:7.1f} µm\n"
            f"I = {res.I_peak[k]/1e10:.4f} MW/cm²"
        )
        return line_g, line_a, im_t, circ_w, circ_c, dot_w, dot_i, txt

    update(0)
    anim = animation.FuncAnimation(fig, update, frames=n_fr, interval=50, blit=False)
    anim._fig_ref = fig            # keep the figure alive for save_animation
    return anim


def save_animation(anim: animation.FuncAnimation, path: str,
                   fps: int = 20, dpi: int = 72) -> str:
    """Write the animation; ``.gif`` uses Pillow, ``.mp4`` needs ffmpeg."""
    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "gif":
        writer = animation.PillowWriter(fps=fps)
    elif ext in ("mp4", "mkv", "webm"):
        if not animation.writers.is_available("ffmpeg"):
            raise RuntimeError("ffmpeg is not available; use a .gif output instead")
        writer = animation.FFMpegWriter(fps=fps, bitrate=4000)
    else:
        raise ValueError("animation output must be .gif or .mp4")
    anim.save(path, writer=writer, dpi=dpi,
              savefig_kwargs={"facecolor": _DARK_BG})
    plt.close(anim._fig_ref)
    return path
