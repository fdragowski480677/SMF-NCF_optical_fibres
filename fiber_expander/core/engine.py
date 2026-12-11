"""
engine.py
=========
FiberExpanderEngine -- physical propagation of a Gaussian beam through the
SMF-28 -> NCF -> Air end-cap fiber expander.

Physics implemented
-------------------
- Complex q-parameter propagation via ABCD matrices
- Free-space propagation:   q_out = q_in + d   (M = [[1,d],[0,1]])
- Flat-interface refraction: q_out = q_in * (n2/n1)  (M = [[1,0],[0,n1/n2]])
- Beam radius w(z) and wavefront radius R(z) at every z point
- Peak intensity I_peak(z) = 2*P / (pi*w^2)
- Safety aperture check: w(z) < safety_factor * R_NCF  inside NCF segment
- Fresnel reflection at flat interface: R_F = ((n1-n2)/(n1+n2))^2
- Back-reflection: the facet reflection returns to the splice after a round
  trip of 2x in glass; its power coupling into the SMF mode is the exact
  Gaussian-Gaussian overlap  eta = 4 / [ (w0/w + w/w0)^2
                                       + (pi n w0 w / (lambda R))^2 ]
  evaluated at z = 2x.
- True air waist and far-field divergence.  A flat interface does NOT change
  the waist radius (w0 stays 5.2 um, only its position moves), so the far-field
  half-angle  lambda/(pi w0 n_air)  is independent of the NCF length.  The NCF
  expands the beam *at the facet* (lower intensity, smaller back-reflection),
  it does not collimate it.

Return value
------------
PropagationResult  -- named dataclass with all arrays and scalar metrics.
"""

from __future__ import annotations

import math
import cmath
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .parameters import SimConfig, CFG
from .abcd import (
    ABCDMatrix,
    free_space,
    refraction,
    q_initial,
    beam_radius,
    wavefront_radius,
    far_field_divergence,
    peak_intensity,
)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ZoneProfile:
    """
    Arrays describing beam properties along one propagation zone.

    Attributes
    ----------
    z     : absolute z-axis positions [m]
    w     : beam radius w(z) [m]
    R     : wavefront radius R(z) [m]
    I     : peak on-axis intensity I_peak(z) [W/m^2]
    q     : complex beam parameter q(z) [m]
    label : human-readable zone name
    """
    z:     np.ndarray
    w:     np.ndarray
    R:     np.ndarray
    I:     np.ndarray
    q:     np.ndarray
    label: str


@dataclass
class PropagationResult:
    """
    Complete output of one FiberExpanderEngine.propagate() call.

    Scalar metrics
    --------------
    w_facet       : beam radius at NCF exit facet (= air entry) [m]
    R_facet       : wavefront radius at NCF exit facet [m]
    theta_FF      : far-field half-angle in air [rad]  = lambda/(pi w0_air n_air)
    z_R_air       : Rayleigh range of the beam in air [m]
    w0_air        : true beam-waist radius in air [m]
    z_waist_air   : waist position measured from the facet [m];
                    negative = virtual waist behind the facet (diverging beam)
    R_fresnel_smf_ncf : Fresnel power reflectance at SMF-NCF interface
    R_fresnel_ncf_air : Fresnel power reflectance at NCF-Air interface
    eta_return    : back-reflection coupling efficiency into SMF [-]
    return_loss_dB: return loss [dB]  RL = -10*log10(R_F * eta_return)
    safety_ok     : True iff w(z) < safety_factor*R_NCF everywhere in NCF

    Zone profiles
    -------------
    smf_zone  : reference -- the SMF mode leaving the fibre directly into air
                (no NCF), drawn on the same z axis as air_zone
                (its facet is at z = x_ncf, waist exactly on the facet)
    ncf_zone  : ZoneProfile for z in [0, x_ncf]  propagating in NCF glass
    air_zone  : ZoneProfile for z in [x_ncf, x_ncf + air_length]  in air
    """
    # Scalar metrics
    w_facet:            float
    R_facet:            float
    theta_FF:           float          # [rad]
    z_R_air:            float          # [m]
    w0_air:             float          # [m]
    z_waist_air:        float          # [m]  (from the facet, <0: behind it)
    R_fresnel_smf_ncf:  float
    R_fresnel_ncf_air:  float
    eta_return:         float
    return_loss_dB:     float
    safety_ok:          bool
    max_w_in_ncf:       float          # [m]  peak beam radius inside NCF

    # Zone profiles
    smf_zone: ZoneProfile
    ncf_zone: ZoneProfile
    air_zone: ZoneProfile

    # Config snapshot
    ncf_length: float                  # x [m] used in this run
    cfg:        SimConfig

    @property
    def ncf_safety_limit(self) -> float:
        """Absolute safety aperture [m] = safety_factor * R_NCF."""
        return self.cfg.ncf.safety_factor * self.cfg.ncf.R

    @property
    def expansion_ratio(self) -> float:
        """w_facet / w0_SMF  (how much the beam was expanded)."""
        return self.w_facet / self.cfg.smf.w0


# ---------------------------------------------------------------------------
# Helper: back-reflection overlap integral
# ---------------------------------------------------------------------------

def _overlap_integral(
    w0_smf: float,
    w_ref: float,
    R_ref: float,
    lambda_0: float,
    n: float = 1.0,
) -> float:
    """
    Power coupling efficiency of a Gaussian beam (radius w_ref, wavefront
    radius R_ref, both in a medium of index n) into the SMF mode, which has
    radius w0_smf and a plane wavefront at the splice.

        eta = 4 / [ (w0/w + w/w0)^2 + (pi n w0 w / (lambda_0 R))^2 ]

    (exact overlap integral of two Gaussians; equals
    (2 w0 w / (w0^2 + w^2))^2 for a plane wavefront, R -> inf.)
    """
    amp = (w0_smf / w_ref + w_ref / w0_smf) ** 2
    if math.isinf(R_ref) or R_ref == 0.0:
        curv = 0.0
    else:
        curv = (math.pi * n * w0_smf * w_ref / (lambda_0 * R_ref)) ** 2
    return 4.0 / (amp + curv)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class FiberExpanderEngine:
    """
    Gaussian beam propagation engine for the fiber end-cap expander.

    The optical layout (along z) is:

        z=0 (SMF waist at splice)
         |--- SMF glass, length x_ncf ---|--- NCF glass, length x_ncf ---|--- Air --->

    Note: in the end-cap geometry the SMF mode waist is located at the
    SMF-NCF splice plane (z=0).  The SMF section shown here represents
    the SMF glass through which the beam has NOT yet propagated (it is
    already at the waist).  We model the NCF as pure free-space propagation
    in glass of index n_NCF = n_SMF, with a refraction interface at z=x_ncf
    (NCF-Air boundary).

    Parameters
    ----------
    cfg : SimConfig
        Simulation configuration.  Defaults to module-level CFG.
    """

    def __init__(self, cfg: SimConfig = CFG) -> None:
        self.cfg = cfg

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def propagate(
        self,
        ncf_length: float,
        air_length: Optional[float] = None,
        num_points: Optional[int] = None,
    ) -> PropagationResult:
        """
        Propagate the Gaussian beam through SMF waist -> NCF -> Air.

        Parameters
        ----------
        ncf_length : float
            Length of the NCF segment [m].
        air_length : float, optional
            Length of air propagation after the facet [m].
            Defaults to cfg.air_length_fixed.
        num_points : int, optional
            Number of z-sample points per zone.
            Defaults to cfg.num_z_points.

        Returns
        -------
        PropagationResult
        """
        cfg = self.cfg
        lam = cfg.lambda_0

        if ncf_length < 0.0:
            raise ValueError(f"ncf_length must be >= 0; got {ncf_length}")

        if air_length is None:
            air_length = cfg.air_length_fixed
        if num_points is None:
            num_points = cfg.num_z_points

        n_smf = cfg.smf.n
        n_ncf = cfg.ncf.n
        n_air = cfg.air.n

        # ------------------------------------------------------------------
        # Initial q-parameter at z=0 (SMF waist = splice plane)
        # ------------------------------------------------------------------
        q0 = q_initial(cfg.smf.w0, n_smf, lam)

        # ------------------------------------------------------------------
        # ZONE 1: propagation inside NCF glass (same index as SMF)
        # ------------------------------------------------------------------
        # At the SMF-NCF interface (z=0), n_SMF == n_NCF so the refraction
        # matrix is identity: q is continuous.  We simply propagate in glass.
        z_ncf_arr = np.linspace(0.0, ncf_length, num_points)
        q_ncf, w_ncf, R_ncf, I_ncf = self._propagate_zone(
            q_start=q0, z_arr=z_ncf_arr, n=n_ncf, lam=lam, p=cfg.p_total,
        )

        # ------------------------------------------------------------------
        # Safety check inside NCF
        # ------------------------------------------------------------------
        w_limit = cfg.ncf.safety_factor * cfg.ncf.R
        safety_ok = bool(np.all(w_ncf < w_limit))
        max_w_ncf = float(np.max(w_ncf))

        # ------------------------------------------------------------------
        # Refraction at NCF-Air interface (z = ncf_length)
        # ------------------------------------------------------------------
        q_at_facet_ncf = q_ncf[-1]   # q just before the interface (in glass)
        M_ref = refraction(n_ncf, n_air)
        q_at_facet_air = M_ref.transform_q(q_at_facet_ncf)

        w_facet = beam_radius(q_at_facet_air, n_air, lam)
        R_facet = wavefront_radius(q_at_facet_air)

        # True waist in air: q = z_w + i z_R  ->  waist where Re(q) = 0.
        # (The flat interface keeps the waist radius; it only moves it.)
        z_waist_air = -q_at_facet_air.real
        z_R_air = q_at_facet_air.imag
        w0_air = beam_radius(complex(0.0, z_R_air), n_air, lam)
        theta_ff = far_field_divergence(w0_air, n_air, lam)

        # ------------------------------------------------------------------
        # ZONE 2 (air propagation)
        # ------------------------------------------------------------------
        z_air_arr = np.linspace(0.0, air_length, num_points)
        q_air, w_air, R_air, I_air = self._propagate_zone(
            q_start=q_at_facet_air, z_arr=z_air_arr, n=n_air, lam=lam,
            p=cfg.p_total,
        )

        # ------------------------------------------------------------------
        # Fresnel reflectances
        # ------------------------------------------------------------------
        R_F_smf_ncf = self._fresnel_R(n_smf, n_ncf)
        R_F_ncf_air = self._fresnel_R(n_ncf, n_air)

        # ------------------------------------------------------------------
        # Back-reflection into the SMF mode
        # ------------------------------------------------------------------
        # The facet reflection travels another x back through the NCF, so at
        # the splice it is the forward beam after a total path of 2x
        # (unfolded mirror).  Its coupling into the SMF mode (a plane-wave
        # waist at the splice) is the exact Gaussian overlap.
        q_back = free_space(2.0 * ncf_length).transform_q(q0)
        eta_ret = _overlap_integral(
            w0_smf=cfg.smf.w0,
            w_ref=beam_radius(q_back, n_ncf, lam),
            R_ref=wavefront_radius(q_back),
            lambda_0=lam,
            n=n_ncf,
        )
        total_return = R_F_ncf_air * eta_ret
        if total_return > 0.0:
            return_loss_dB = -10.0 * math.log10(total_return)
        else:
            return_loss_dB = float("inf")

        # ------------------------------------------------------------------
        # Reference: the same SMF mode leaving the fibre straight into air,
        # drawn on the air z axis (its facet / waist at z = ncf_length).
        # ------------------------------------------------------------------
        q_ref0 = q_initial(cfg.smf.w0, n_air, lam)
        z_ref_arr = z_air_arr
        q_smf, w_smf, R_smf, I_smf = self._propagate_zone(
            q_start=q_ref0, z_arr=z_ref_arr, n=n_air, lam=lam, p=cfg.p_total,
        )

        smf_zone = ZoneProfile(
            z=z_ref_arr + ncf_length, w=w_smf, R=R_smf, I=I_smf, q=q_smf,
            label="Direct SMF-28 exit (no NCF)",
        )
        ncf_zone = ZoneProfile(
            z=z_ncf_arr, w=w_ncf, R=R_ncf, I=I_ncf, q=q_ncf,
            label=f"NCF (x={ncf_length*1e3:.2f} mm)",
        )
        air_zone = ZoneProfile(
            z=z_air_arr + ncf_length, w=w_air, R=R_air, I=I_air, q=q_air,
            label="Air",
        )

        return PropagationResult(
            w_facet=w_facet,
            R_facet=R_facet,
            theta_FF=theta_ff,
            z_R_air=z_R_air,
            w0_air=w0_air,
            z_waist_air=z_waist_air,
            R_fresnel_smf_ncf=R_F_smf_ncf,
            R_fresnel_ncf_air=R_F_ncf_air,
            eta_return=eta_ret,
            return_loss_dB=return_loss_dB,
            safety_ok=safety_ok,
            max_w_in_ncf=max_w_ncf,
            smf_zone=smf_zone,
            ncf_zone=ncf_zone,
            air_zone=air_zone,
            ncf_length=ncf_length,
            cfg=cfg,
        )

    def sweep(self) -> "SweepResult":
        """
        Sweep NCF length x from cfg.sweep_x_min to cfg.sweep_x_max in steps
        of cfg.sweep_x_step.

        Returns SweepResult with arrays and optimal NCF length x_opt.
        """
        cfg = self.cfg
        x_arr = np.arange(cfg.sweep_x_min, cfg.sweep_x_max + cfg.sweep_x_step * 0.5,
                          cfg.sweep_x_step)

        w_facets    = np.zeros(len(x_arr))
        theta_ffs   = np.zeros(len(x_arr))
        safe_flags  = np.zeros(len(x_arr), dtype=bool)
        max_w_ncfs  = np.zeros(len(x_arr))
        return_loss = np.zeros(len(x_arr))

        for i, x in enumerate(x_arr):
            res = self.propagate(ncf_length=float(x))
            w_facets[i]   = res.w_facet
            theta_ffs[i]  = res.theta_FF
            safe_flags[i] = res.safety_ok
            max_w_ncfs[i] = res.max_w_in_ncf
            return_loss[i] = res.return_loss_dB

        # Optimal x: largest w_facet under safety constraint
        safe_mask = safe_flags
        if not np.any(safe_mask):
            x_opt_idx = 0  # fallback: no safe solution found
        else:
            # Among safe configurations, pick maximum w_facet
            w_safe = np.where(safe_mask, w_facets, -np.inf)
            x_opt_idx = int(np.argmax(w_safe))

        return SweepResult(
            x_arr=x_arr,
            w_facets=w_facets,
            theta_ffs=theta_ffs,
            safe_flags=safe_flags,
            max_w_ncfs=max_w_ncfs,
            return_loss_dB=return_loss,
            x_opt_idx=x_opt_idx,
            cfg=cfg,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _propagate_zone(
        q_start: complex,
        z_arr: np.ndarray,
        n: float,
        lam: float,
        p: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Propagate q from z_arr[0] to every z in z_arr inside one homogeneous
        medium of index n (vectorised free-space ABCD:  q(z) = q_start + dz).
        Returns (q_arr, w_arr, R_arr, I_arr).
        """
        dz = np.asarray(z_arr, dtype=float) - float(z_arr[0])
        if np.any(dz < 0.0):
            raise ValueError("z_arr must be non-decreasing")
        q_arr = q_start + dz                      # complex array
        inv_q = 1.0 / q_arr
        if np.any(inv_q.imag >= 0.0):
            raise ValueError("Im(1/q) must be negative for a physical beam")
        w_arr = np.sqrt(-lam / (math.pi * n * inv_q.imag))
        with np.errstate(divide="ignore"):
            R_arr = np.where(inv_q.real == 0.0, np.inf, 1.0 / inv_q.real)
        I_arr = 2.0 * p / (math.pi * w_arr**2)
        return q_arr, w_arr, R_arr, I_arr

    @staticmethod
    def _fresnel_R(n1: float, n2: float) -> float:
        """
        Normal-incidence Fresnel power reflectance.
            R_F = ((n1 - n2) / (n1 + n2))^2
        """
        return ((n1 - n2) / (n1 + n2)) ** 2


# ---------------------------------------------------------------------------
# Sweep result container
# ---------------------------------------------------------------------------

@dataclass
class SweepResult:
    """
    Results of a parameter sweep over NCF length x.

    Attributes
    ----------
    x_arr        : NCF length values [m]
    w_facets     : exit beam radius for each x [m]
    theta_ffs    : far-field divergence for each x [rad]
    safe_flags   : True where w(z) < safety limit inside NCF
    max_w_ncfs   : peak beam radius inside NCF for each x [m]
    return_loss_dB : return loss [dB] for each x
    x_opt_idx    : index into x_arr of the optimal NCF length
    cfg          : SimConfig used for the sweep
    """
    x_arr:          np.ndarray
    w_facets:       np.ndarray
    theta_ffs:      np.ndarray
    safe_flags:     np.ndarray
    max_w_ncfs:     np.ndarray
    return_loss_dB: np.ndarray
    x_opt_idx:      int
    cfg:            SimConfig

    @property
    def x_opt(self) -> float:
        """Optimal NCF length [m]."""
        return float(self.x_arr[self.x_opt_idx])

    @property
    def w_opt(self) -> float:
        """Exit beam radius at optimal NCF length [m]."""
        return float(self.w_facets[self.x_opt_idx])

    @property
    def theta_opt(self) -> float:
        """Far-field divergence at optimal NCF length [rad]."""
        return float(self.theta_ffs[self.x_opt_idx])

    @property
    def rl_opt(self) -> float:
        """Return loss at optimal NCF length [dB]."""
        return float(self.return_loss_dB[self.x_opt_idx])
