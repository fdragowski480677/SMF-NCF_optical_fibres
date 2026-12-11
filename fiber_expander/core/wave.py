"""
wave.py
=======
Scalar wave-optics (angular-spectrum) propagation of an *arbitrary* transverse
field through  SMF-28 -> NCF -> air.

Why this module exists
----------------------
The q-parameter / ABCD engine (engine.py) is exact for a fundamental Gaussian
beam only.  This module propagates the full complex 2-D field, so it also
handles non-Gaussian beams (Hermite-Gauss, Laguerre-Gauss / vortex,
super-Gaussian, off-axis and tilted beams) and gives the same result as the
ABCD engine for a Gaussian (this is verified in tests/test_wave.py).

Physics
-------
* Field normalisation: ``|E|^2`` is the intensity [W/m^2] and ``sum |E|^2 dA``
  is the power, so the plane-wave amplitudes carry power flux directly.
* Free propagation over d in a medium of index n (exact scalar, *not*
  paraxial):   A(kx,ky) -> A * exp(i kz d),
  kz = sqrt((n k0)^2 - kx^2 - ky^2); evanescent components decay.
* NCF-air facet: the transverse wave-vector is conserved (Snell's law), each
  plane-wave component is transmitted with the unpolarised Fresnel power
  transmittance T(kt) = 1 - R(kt)  (T = 0 beyond the critical angle).
  Power is conserved: transmitted + reflected = incident.
* Reflected light returns through the NCF and is projected onto the launch
  mode -> numerical return loss (valid for any beam shape).
* Cladding: the NCF is only R = 62.5 um in radius and, surrounded by air,
  guides light by total internal reflection at its side wall.
    - ``boundary="reflect"`` (default): split-step (beam-propagation) with a
      glass/air refractive-index step at r = R.  Power is conserved, light
      hitting the wall is reflected back into the rod.  The index step is
      capped (``WALL_KAPPA``) so the split-step stays accurate; any
      beam at moderate angles is still reflected essentially perfectly.
    - ``boundary="absorb"``: everything beyond r > R is removed after every
      step and reported as loss (pessimistic: what the 0.8*R safety rule
      is meant to avoid).
    - ``boundary="none"``: the cladding is ignored (unbounded glass).
  At the exit facet the glass ends at r = R, so power outside it is cut
  for "reflect" and "absorb".

The SMF section itself is a loss-free guide for the launch mode: its field
does not change along z, only the NCF and air sections need propagating.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from numpy.polynomial.hermite import hermval
from scipy import fft as sfft
from scipy.ndimage import map_coordinates
from scipy.special import eval_genlaguerre

from .parameters import SimConfig, CFG


#: Largest |phase rate| [rad/m] of the glass/air index step in the split-step
#: wall model; the physical value (n_glass - n_air) k0 ~ 1.8e6 rad/m is capped
#: for numerical accuracy.  Still a barrier far above the transverse kinetic
#: energy  k theta^2 / 2  of any beam that is paraxial enough to be guided.
WALL_KAPPA: float = 4.0e5

#: Maximum glass step of the split-step integration [m].
DZ_MAX: float = 5.0e-6


# ---------------------------------------------------------------------------
# Beam definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BeamSpec:
    """
    Description of the launch field at the SMF-NCF splice (a waist, z = 0).

    kind     : "gaussian" | "hg" | "lg" | "supergauss"
    m, n     : Hermite-Gauss orders (kind="hg")      -> HG_mn
    p, l     : Laguerre-Gauss radial / azimuthal orders (kind="lg") -> LG_pl
    order    : super-Gaussian order (kind="supergauss"); 1 = Gaussian
    offset_x : lateral displacement of the beam centre [m]
    tilt_x   : tilt of the beam inside the glass [rad]
    """
    kind: str = "gaussian"
    m: int = 0
    n: int = 0
    p: int = 0
    l: int = 0
    order: int = 4
    offset_x: float = 0.0
    tilt_x: float = 0.0

    @property
    def label(self) -> str:
        if self.kind == "hg":
            s = f"HG{self.m}{self.n}"
        elif self.kind == "lg":
            s = f"LG p={self.p} l={self.l}"
        elif self.kind == "supergauss":
            s = f"super-Gaussian (order {self.order})"
        else:
            s = "Gaussian (LP01)"
        extra = []
        if self.offset_x:
            extra.append(f"offset {self.offset_x*1e6:.1f} um")
        if self.tilt_x:
            extra.append(f"tilt {self.tilt_x*1e3:.1f} mrad")
        return s + (" [" + ", ".join(extra) + "]" if extra else "")

    @staticmethod
    def parse(text: str, offset_x: float = 0.0, tilt_x: float = 0.0) -> "BeamSpec":
        """
        Parse the CLI notation:  gaussian | lp11 | hg:M,N | lg:P,L | supergauss[:ORDER]
        ("lp11" = HG10, the two-lobed mode of a few-mode fibre.)
        """
        t = text.strip().lower()
        kw = dict(offset_x=offset_x, tilt_x=tilt_x)
        if t in ("gaussian", "gauss", "lp01", "hg00"):
            return BeamSpec("gaussian", **kw)
        if t in ("lp11", "lp11a"):
            return BeamSpec("hg", m=1, n=0, **kw)
        if t == "lp11b":
            return BeamSpec("hg", m=0, n=1, **kw)
        mm = re.fullmatch(r"(hg|lg):(-?\d+),(-?\d+)", t)
        if mm:
            a, b = int(mm.group(2)), int(mm.group(3))
            if mm.group(1) == "hg":
                if a < 0 or b < 0:
                    raise ValueError("HG orders must be >= 0")
                return BeamSpec("hg", m=a, n=b, **kw)
            if a < 0:
                raise ValueError("LG radial order p must be >= 0")
            return BeamSpec("lg", p=a, l=b, **kw)
        mm = re.fullmatch(r"supergauss(?::(\d+))?", t)
        if mm:
            return BeamSpec("supergauss", order=int(mm.group(1) or 4), **kw)
        raise ValueError(
            f"Unknown beam {text!r}; use gaussian, lp11, hg:M,N, lg:P,L or supergauss[:N]"
        )


def _unnormalised_field(spec: BeamSpec, X: np.ndarray, Y: np.ndarray,
                        w0: float, k_glass: float) -> np.ndarray:
    """Complex field of the requested beam on the grid (arbitrary scale)."""
    x = X - spec.offset_x
    y = Y
    r2 = x * x + y * y
    if spec.kind == "gaussian":
        E = np.exp(-r2 / w0**2).astype(complex)
    elif spec.kind == "hg":
        cm = np.zeros(spec.m + 1); cm[-1] = 1.0
        cn = np.zeros(spec.n + 1); cn[-1] = 1.0
        s = math.sqrt(2.0) / w0
        E = (hermval(s * x, cm) * hermval(s * y, cn)
             * np.exp(-r2 / w0**2)).astype(complex)
    elif spec.kind == "lg":
        al = abs(spec.l)
        rho2 = 2.0 * r2 / w0**2
        E = (rho2 ** (al / 2.0) * eval_genlaguerre(spec.p, al, rho2)
             * np.exp(-r2 / w0**2) * np.exp(1j * spec.l * np.arctan2(y, x)))
    elif spec.kind == "supergauss":
        E = np.exp(-((np.sqrt(r2) / w0) ** (2 * spec.order))).astype(complex)
    else:
        raise ValueError(f"unknown beam kind {spec.kind!r}")
    if spec.tilt_x:
        E = E * np.exp(1j * k_glass * spec.tilt_x * X)
    return E


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

@dataclass
class Grid:
    """Square transverse grid + its spatial-frequency grid."""
    n: int
    dx: float
    x: np.ndarray = field(repr=False)
    X: np.ndarray = field(repr=False)
    Y: np.ndarray = field(repr=False)
    KT2: np.ndarray = field(repr=False)   # kx^2 + ky^2  [rad^2/m^2]
    KX: np.ndarray = field(repr=False)
    KY: np.ndarray = field(repr=False)

    @property
    def window(self) -> float:
        return self.n * self.dx

    @classmethod
    def make(cls, n: int, dx: float) -> "Grid":
        x = (np.arange(n) - n // 2) * dx
        X, Y = np.meshgrid(x, x)              # X varies along axis 1
        k = 2.0 * np.pi * sfft.fftfreq(n, dx)
        KX, KY = np.meshgrid(k, k)
        return cls(n=n, dx=dx, x=x, X=X, Y=Y, KT2=KX**2 + KY**2, KX=KX, KY=KY)


def _fft2(a):  return sfft.fft2(a, workers=-1)
def _ifft2(a): return sfft.ifft2(a, workers=-1)


def _kz(grid: Grid, n_med: float, k0: float) -> np.ndarray:
    """kz of every plane-wave component (imaginary for evanescent waves)."""
    return np.sqrt(((n_med * k0) ** 2 - grid.KT2).astype(complex))


def second_moments(I: np.ndarray, grid: Grid) -> Tuple[float, float, float, float, float]:
    """
    Power and second-moment (D4-sigma) radii of an intensity map.

    Returns (P, wx, wy, xc, yc) with  w = 2*sigma  (equals the 1/e^2 radius
    for a Gaussian).
    """
    dA = grid.dx**2
    Ix = I.sum(axis=0)          # marginal along x  (sum over y)
    Iy = I.sum(axis=1)
    P = float(Ix.sum() * dA)
    if P <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    sx = float(Ix.sum()); sy = float(Iy.sum())
    xc = float((Ix * grid.x).sum() / sx)
    yc = float((Iy * grid.x).sum() / sy)
    vx = float((Ix * (grid.x - xc) ** 2).sum() / sx)
    vy = float((Iy * (grid.x - yc) ** 2).sum() / sy)
    return P, 2.0 * math.sqrt(vx), 2.0 * math.sqrt(vy), xc, yc


def beam_quality(E: np.ndarray, grid: Grid) -> Tuple[float, float]:
    """
    Second-moment beam-quality factors (M2x, M2y) of a field that sits at a
    waist (no phase curvature):  M2 = 2 * sigma_x * sigma_kx.
    A Gaussian gives exactly 1; HG_m gives 2m+1; LG_pl gives 2p+|l|+1.
    """
    I = np.abs(E) ** 2
    S = np.abs(_fft2(E)) ** 2
    out = []
    for axis_I, axis_S, kk in ((0, 0, grid.KX), (1, 1, grid.KY)):
        # marginals: x -> sum over y (axis 0); y -> sum over x (axis 1)
        Ix = I.sum(axis=axis_I)
        sig_x = _std(grid.x, Ix)
        kvec = kk[0, :] if axis_I == 0 else kk[:, 0]
        Sk = S.sum(axis=axis_S)
        sig_k = _std(kvec, Sk)
        out.append(2.0 * sig_x * sig_k)
    return out[0], out[1]


def _std(v: np.ndarray, weights: np.ndarray) -> float:
    s = weights.sum()
    mu = (weights * v).sum() / s
    return float(math.sqrt((weights * (v - mu) ** 2).sum() / s))


# ---------------------------------------------------------------------------
# Fresnel
# ---------------------------------------------------------------------------

def fresnel_reflectance_k(grid: Grid, n1: float, n2: float, k0: float) -> np.ndarray:
    """
    Unpolarised Fresnel *power* reflectance R(kt) of a flat n1 -> n2 interface
    for every plane-wave component of the grid (R = 1 beyond the critical
    angle).
    """
    s1 = np.sqrt(grid.KT2) / (n1 * k0)
    s1c = np.minimum(s1, 1.0)
    c1 = np.sqrt(1.0 - s1c**2)
    s2 = n1 / n2 * s1
    tir = s2 >= 1.0
    c2 = np.sqrt(np.maximum(1.0 - np.minimum(s2, 1.0) ** 2, 0.0))
    rs = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
    rp = (n1 * c2 - n2 * c1) / (n1 * c2 + n2 * c1)
    R = 0.5 * (rs**2 + rp**2)
    R[tir] = 1.0
    return R


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class WaveResult:
    """Everything the wave simulation produces (all SI units)."""
    beam: BeamSpec
    cfg: SimConfig
    grid: Grid
    ncf_length: float
    air_length: float
    boundary: str

    z: np.ndarray                 # sample positions along the axis [m]
    in_air: np.ndarray            # bool, True for z > facet
    wx: np.ndarray
    wy: np.ndarray
    w_eff: np.ndarray             # sqrt((wx^2+wy^2)/2)
    I_peak: np.ndarray            # max |E|^2 [W/m^2] for 1 W launched
    power: np.ndarray             # power in the window, relative to launch
    power_in_clad: np.ndarray     # glass part only: power inside r < R_clad

    proj: np.ndarray              # (Nz, N) intensity marginal  I(x) = sum_y I dy [W/m]
    img_index: np.ndarray         # indices into z for which images are stored
    img_halfwidth: np.ndarray     # half field of view of every image [m]
    images: np.ndarray            # (K, V, V) float32 intensity, V x V samples

    m2x: float
    m2y: float
    w0_eff: float                 # second-moment radius of the launch field
    T_facet: float                # power transmitted into air at the facet
    loss_clad: float              # power absorbed at the cladding (NCF section)
    return_loss_dB: float         # numerical return loss of the facet reflection
    edge_power: float             # power within 5 % of the window edge (diagnostic)

    @property
    def z_facet(self) -> float:
        return self.ncf_length

    @property
    def m2(self) -> float:
        return math.sqrt(self.m2x * self.m2y)

    @property
    def clip_ok(self) -> bool:
        """True when the cladding did not remove a noticeable power share."""
        return self.loss_clad < 1e-3


# ---------------------------------------------------------------------------
# Grid selection
# ---------------------------------------------------------------------------

def auto_grid(cfg: SimConfig, spec: BeamSpec, ncf_length: float, air_length: float,
              n_max: int = 2048) -> Grid:
    """
    Choose a window / sampling that resolves the launch field and contains the
    beam all the way to the end of the air section.
    """
    w0 = cfg.smf.w0
    lam = cfg.lambda_0
    k0 = 2.0 * math.pi / lam
    n_g = cfg.ncf.n

    g0 = Grid.make(512, w0 / 3.5)
    E0 = _unnormalised_field(spec, g0.X, g0.Y, w0, n_g * k0)
    m2x, m2y = beam_quality(E0 * np.exp(-1j * n_g * k0 * spec.tilt_x * g0.X)
                            if spec.tilt_x else E0, g0)
    m2 = max(m2x, m2y, 1.0)
    _, wx, wy, _, _ = second_moments(np.abs(E0) ** 2, g0)
    w_in = max(wx, wy, w0)

    path = ncf_length / n_g + air_length         # equivalent free-space path
    w_end = w_in * math.sqrt(1.0 + (m2 * lam * path / (math.pi * w_in**2)) ** 2)
    shift = abs(spec.offset_x) + abs(spec.tilt_x) * n_g * path
    half = shift + 2.6 * w_end + 4.0 * w_in
    half = max(half, 1.6 * cfg.ncf.R)

    dx_target = w_in / (3.5 * max(1.0, math.sqrt(m2)))
    n = sfft.next_fast_len(int(math.ceil(2.0 * half / dx_target)))
    n = max(256, min(n, n_max))
    if n % 2:
        n += 1
    return Grid.make(n, 2.0 * half / n)


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def simulate(
    cfg: SimConfig = CFG,
    beam: BeamSpec = BeamSpec(),
    ncf_length: Optional[float] = None,
    air_length: Optional[float] = None,
    n_frames: int = 240,
    boundary: str = "reflect",
    grid: Optional[Grid] = None,
    n_images: int = 120,
    image_size: int = 160,
) -> WaveResult:
    """
    Propagate ``beam`` from the splice through the NCF into air.

    Parameters
    ----------
    ncf_length, air_length : [m]; default cfg.ncf_length_fixed / air_length_fixed
    n_frames   : number of z samples (split between NCF and air by length)
    boundary   : "reflect" (TIR at the rod wall, default) | "absorb" | "none"
    n_images   : how many frames also keep a 2-D transverse image
    """
    if boundary not in ("reflect", "absorb", "none"):
        raise ValueError("boundary must be 'reflect', 'absorb' or 'none'")
    x_ncf = cfg.ncf_length_fixed if ncf_length is None else float(ncf_length)
    L_air = cfg.air_length_fixed if air_length is None else float(air_length)
    if x_ncf < 0 or L_air < 0:
        raise ValueError("lengths must be >= 0")

    lam = cfg.lambda_0
    k0 = 2.0 * math.pi / lam
    n_g, n_a = cfg.ncf.n, cfg.air.n
    R_clad = cfg.ncf.R
    g = grid if grid is not None else auto_grid(cfg, beam, x_ncf, L_air)

    # ---- launch field (unit power) ---------------------------------------
    E0 = _unnormalised_field(beam, g.X, g.Y, cfg.smf.w0, n_g * k0)
    E0 = E0 / math.sqrt(float((np.abs(E0) ** 2).sum() * g.dx**2)) * math.sqrt(cfg.p_total)
    P0 = float((np.abs(E0) ** 2).sum() * g.dx**2)
    carrier_free = E0 * np.exp(-1j * n_g * k0 * beam.tilt_x * g.X) if beam.tilt_x else E0
    m2x, m2y = beam_quality(carrier_free, g)
    _, wx0, wy0, _, _ = second_moments(np.abs(E0) ** 2, g)
    w0_eff = math.sqrt(0.5 * (wx0**2 + wy0**2))

    # ---- sample positions -------------------------------------------------
    if x_ncf > 0:
        n_g_pts = max(8, int(round(n_frames * x_ncf / max(x_ncf + L_air, 1e-12))))
        z_glass = np.linspace(0.0, x_ncf, n_g_pts)
    else:
        z_glass = np.array([0.0])
    n_a_pts = max(8, n_frames - len(z_glass) + 1) if L_air > 0 else 1
    z_air = x_ncf + np.linspace(0.0, L_air, n_a_pts)[1:] if L_air > 0 else np.array([])
    z = np.concatenate([z_glass, z_air])
    in_air = z > x_ncf + 1e-15
    Nz = len(z)

    # which frames get a 2-D image
    k_img = np.unique(np.linspace(0, Nz - 1, min(n_images, Nz)).round().astype(int))
    img_slot = {int(k): i for i, k in enumerate(k_img)}
    images = np.zeros((len(k_img), image_size, image_size), dtype=np.float32)
    halfw = np.zeros(len(k_img))

    wx = np.zeros(Nz); wy = np.zeros(Nz); I_peak = np.zeros(Nz)
    power = np.zeros(Nz); p_clad = np.full(Nz, np.nan)
    proj = np.zeros((Nz, g.n), dtype=np.float32)

    clad_mask = (g.X**2 + g.Y**2) <= R_clad**2
    outside = ~clad_mask
    wall_rate = -min((n_g - n_a) * k0, WALL_KAPPA)      # phase rate beyond r > R

    def record(k: int, E: np.ndarray, glass: bool) -> None:
        I = np.abs(E) ** 2
        P, wxk, wyk, _, _ = second_moments(I, g)
        wx[k], wy[k], power[k] = wxk, wyk, P / P0
        I_peak[k] = float(I.max())
        proj[k] = (I.sum(axis=0) * g.dx).astype(np.float32)
        if glass:
            p_clad[k] = float(I[clad_mask].sum() * g.dx**2) / P0
        if k in img_slot:
            s = img_slot[k]
            hw = max(2.6 * max(wxk, wyk), 3.0 * g.dx * 4)
            hw = min(hw, 0.48 * g.window)
            halfw[s] = hw
            u = (np.linspace(-hw, hw, image_size) / g.dx) + g.n // 2
            rows, cols = np.meshgrid(u, u, indexing="ij")
            images[s] = map_coordinates(I, [rows, cols], order=1, mode="constant").astype(np.float32)

    # ---- NCF (glass) section: step the field, absorb at the cladding ------
    kz_g = _kz(g, n_g, k0)
    E = E0.copy()
    lost = 0.0
    record(0, E, True)
    for k in range(1, len(z_glass)):
        dz = z_glass[k] - z_glass[k - 1]
        if boundary == "reflect":
            # Strang split-step: wall phase screen / diffraction / wall screen
            sub = max(1, int(math.ceil(dz / DZ_MAX)))
            ds = dz / sub
            Hd = np.exp(1j * kz_g * ds)
            half = np.where(outside, np.exp(0.5j * wall_rate * ds), 1.0)
            full = half * half
            E = E * half
            for s_i in range(sub):
                E = _ifft2(_fft2(E) * Hd)
                E = E * (full if s_i < sub - 1 else half)
        else:
            E = _ifft2(_fft2(E) * np.exp(1j * kz_g * dz))
            if boundary == "absorb":
                before = float((np.abs(E) ** 2).sum() * g.dx**2)
                E = E * clad_mask
                lost += before - float((np.abs(E) ** 2).sum() * g.dx**2)
        record(k, E, True)
    E_facet = E
    if boundary != "none":      # the glass ends at r = R
        before = float((np.abs(E_facet) ** 2).sum() * g.dx**2)
        E_facet = E_facet * clad_mask
        lost += before - float((np.abs(E_facet) ** 2).sum() * g.dx**2)
    P_facet = float((np.abs(E_facet) ** 2).sum() * g.dx**2)

    # ---- facet: Snell + Fresnel, then air ---------------------------------
    R_k = fresnel_reflectance_k(g, n_g, n_a, k0)
    A_f = _fft2(E_facet)
    A_air = A_f * np.sqrt(1.0 - R_k)
    kz_a = _kz(g, n_a, k0)
    T_facet = float((np.abs(A_air) ** 2).sum()) / max(float((np.abs(A_f) ** 2).sum()), 1e-300)

    for j, zj in enumerate(z_air):
        k = len(z_glass) + j
        Ea = _ifft2(A_air * np.exp(1j * kz_a * (zj - x_ncf)))
        record(k, Ea, False)

    # ---- numerical return loss: reflect, go back, project onto launch mode
    A_back = A_f * np.sqrt(R_k) * np.exp(1j * kz_g * x_ncf)
    E_back = _ifft2(A_back)
    overlap = np.sum(E_back * np.conj(E0)) * g.dx**2
    # power coupled into the launch mode, as a fraction of the launched power
    coupled = abs(overlap) ** 2 / (P0 * P0)
    rl_db = -10.0 * math.log10(coupled) if coupled > 0 else math.inf

    edge = max(1, g.n // 20)
    last = E if L_air == 0.0 else Ea
    Ilast = np.abs(last) ** 2
    edge_p = float((Ilast[:edge].sum() + Ilast[-edge:].sum()
                    + Ilast[edge:-edge, :edge].sum() + Ilast[edge:-edge, -edge:].sum())
                   * g.dx**2) / max(float(Ilast.sum() * g.dx**2), 1e-300)

    return WaveResult(
        beam=beam, cfg=cfg, grid=g, ncf_length=x_ncf, air_length=L_air,
        boundary=boundary, z=z, in_air=in_air, wx=wx, wy=wy,
        w_eff=np.sqrt(0.5 * (wx**2 + wy**2)), I_peak=I_peak, power=power,
        power_in_clad=p_clad, proj=proj, img_index=k_img, img_halfwidth=halfw,
        images=images, m2x=m2x, m2y=m2y, w0_eff=w0_eff, T_facet=T_facet,
        loss_clad=lost / P0, return_loss_dB=rl_db, edge_power=edge_p,
    )
