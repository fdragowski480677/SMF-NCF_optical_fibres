"""
abcd.py
=======
ABCD ray-transfer matrix algebra for Gaussian beam (q-parameter) propagation.

Implements:
  - ABCDMatrix  -- 2x2 ray-transfer matrix with determinant guard and cascade
  - free_space  -- propagation matrix M = [[1,d],[0,1]]
  - refraction  -- flat-interface matrix M = [[1,0],[0,n1/n2]]
"""

from __future__ import annotations

import math
import cmath
from dataclasses import dataclass
from typing import Tuple


# ---------------------------------------------------------------------------
# ABCD Matrix
# ---------------------------------------------------------------------------

@dataclass
class ABCDMatrix:
    """
    2x2 ABCD ray-transfer matrix.

    Stored as four scalars A, B, C, D (may be complex in general,
    but for lossless real optics they are real-valued).

    Convention:  [n_out * u']   [A  B] [n_in * u']
                 [        r ] = [C  D] [        r]
    where r is ray height and u' = n*theta the reduced angle.

    For our use the Gaussian beam q-parameter transforms as:
        q_out = (A * q_in + B) / (C * q_in + D)
    """

    A: complex
    B: complex
    C: complex
    D: complex

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def det(self) -> complex:
        """Determinant: should equal n_in/n_out (= 1.0 for same-medium)."""
        return self.A * self.D - self.B * self.C

    def is_unimodular(self, abs_tol: float = 1e-12) -> bool:
        """Return True iff |det(M) - 1| < abs_tol."""
        return abs(self.det - 1.0) < abs_tol

    # ------------------------------------------------------------------
    # Cascade (matrix multiplication, rightmost = first optical element)
    # ------------------------------------------------------------------

    def __matmul__(self, other: "ABCDMatrix") -> "ABCDMatrix":
        """
        M_total = self @ other  (self acts AFTER other on the beam).
        Equivalent to numpy matmul for 2x2.
        """
        return ABCDMatrix(
            A=self.A * other.A + self.B * other.C,
            B=self.A * other.B + self.B * other.D,
            C=self.C * other.A + self.D * other.C,
            D=self.C * other.B + self.D * other.D,
        )

    # ------------------------------------------------------------------
    # q-parameter transform
    # ------------------------------------------------------------------

    def transform_q(self, q_in: complex) -> complex:
        """
        Apply ABCD transform to complex beam parameter q.

            q_out = (A * q_in + B) / (C * q_in + D)
        """
        return (self.A * q_in + self.B) / (self.C * q_in + self.D)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"ABCDMatrix([[{self.A:.6g}, {self.B:.6g}],\n"
            f"            [{self.C:.6g}, {self.D:.6g}]])"
            f"  det={self.det:.6g}"
        )


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def free_space(d: float) -> ABCDMatrix:
    """
    Free-space (or homogeneous medium) propagation matrix.

        M = [[1, d],
             [0, 1]]

    Parameters
    ----------
    d : float
        Propagation distance [m].  Must be >= 0.
    """
    if d < 0.0:
        raise ValueError(f"Propagation distance must be non-negative; got d={d!r}")
    return ABCDMatrix(A=1.0, B=float(d), C=0.0, D=1.0)


def refraction(n1: float, n2: float) -> ABCDMatrix:
    """
    Flat-interface refraction matrix (paraxial).

        M = [[1,      0  ],
             [0, n1 / n2 ]]

    Parameters
    ----------
    n1 : float
        Refractive index of the incoming medium.
    n2 : float
        Refractive index of the outgoing medium.

    Note
    ----
    det(M) = n1/n2.  Determinant is NOT 1 unless n1 == n2.
    The q-parameter transform collapses to:
        q_out = q_in * (n2 / n1)
    which preserves the beam-waist position and scales the Rayleigh range.
    """
    if n1 <= 0 or n2 <= 0:
        raise ValueError(f"Refractive indices must be positive; got n1={n1}, n2={n2}")
    return ABCDMatrix(A=1.0, B=0.0, C=0.0, D=n1 / n2)


# ---------------------------------------------------------------------------
# Gaussian beam parameter helpers
# ---------------------------------------------------------------------------

def q_initial(w0: float, n: float, lambda_0: float) -> complex:
    """
    Complex beam parameter at the beam waist (R -> inf, purely imaginary).

        q_0 = i * pi * n * w0^2 / lambda_0

    Parameters
    ----------
    w0       : beam waist radius [m]
    n        : refractive index of the medium at the waist
    lambda_0 : free-space wavelength [m]
    """
    return complex(0.0, math.pi * n * w0**2 / lambda_0)


def beam_radius(q: complex, n: float, lambda_0: float) -> float:
    """
    Gaussian beam 1/e^2 intensity radius from complex q.

        w(z) = sqrt( -lambda_0 / (pi * n * Im(1/q)) )

    Im(1/q) is always negative for a physical (diverging/converging) beam.
    """
    inv_q = 1.0 / q
    imag_inv_q = inv_q.imag
    if imag_inv_q >= 0.0:
        raise ValueError(
            f"Im(1/q) must be negative for a physical Gaussian beam; "
            f"got {imag_inv_q:.6g}  (q={q!r})"
        )
    return math.sqrt(-lambda_0 / (math.pi * n * imag_inv_q))


def wavefront_radius(q: complex) -> float:
    """
    Wavefront radius of curvature R(z) = 1 / Re(1/q).

    Returns float('inf') when the beam is at its waist (Re(1/q) == 0).
    """
    inv_q = 1.0 / q
    real_inv_q = inv_q.real
    if real_inv_q == 0.0:
        return float("inf")
    return 1.0 / real_inv_q


def far_field_divergence(w_facet: float, n_out: float, lambda_0: float) -> float:
    """
    Far-field half-angle divergence [rad] for Gaussian beam exiting into medium n_out.

        theta_FF = lambda_0 / (pi * w_facet * n_out)

    Parameters
    ----------
    w_facet  : beam waist radius at exit facet [m]
    n_out    : refractive index of the exit medium (air = 1.0)
    lambda_0 : free-space wavelength [m]
    """
    return lambda_0 / (math.pi * w_facet * n_out)


def peak_intensity(w: float, p_total: float) -> float:
    """
    On-axis peak intensity of a Gaussian beam [W/m^2].

        I_peak = 2 * P_total / (pi * w^2)
    """
    return 2.0 * p_total / (math.pi * w**2)
