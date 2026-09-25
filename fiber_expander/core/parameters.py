"""
parameters.py
=============
Physical constants and geometry parameters for the SMF-28 -> NCF -> Air
fiber end-cap beam expander simulation.

All values are taken verbatim from simulation_spec.xml v1.0.
SI units used internally (meters).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Fundamental physical constants
# ---------------------------------------------------------------------------

#: Free-space wavelength [m]
LAMBDA_0: float = 1550e-9  # 1550 nm

#: Free-space wavenumber [rad/m]
K_0: float = 2.0 * math.pi / LAMBDA_0

#: Total launched power for intensity calculations [W]
P_TOTAL: float = 1.0  # normalised; scale by actual power externally


# ---------------------------------------------------------------------------
# Medium descriptors
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MediumParams:
    """Refractive index and name of an optical medium."""
    name: str
    n: float


@dataclass(frozen=True)
class SMF28Params:
    """
    SMF-28 single-mode fibre parameters at 1550 nm.

    Attributes
    ----------
    w0 : float
        Mode-field waist radius [m].  MFD = 10.4 um -> w0 = 5.2 um.
    n : float
        Effective / core refractive index used for Gaussian propagation.
    """
    w0: float = 5.2e-6   # 5.2 um (MFD / 2)
    n: float  = 1.444    # SMF-28 core at 1550 nm


@dataclass(frozen=True)
class NCFParams:
    """
    No-Core Fibre (coreless) segment parameters.

    Attributes
    ----------
    n : float
        Refractive index of the NCF glass (= SMF cladding).
    R : float
        Physical cladding radius [m].  OD = 125 um -> R = 62.5 um.
    safety_factor : float
        Beam radius must satisfy  w(z) < safety_factor * R  inside NCF.
    """
    n: float            = 1.444
    R: float            = 62.5e-6   # 62.5 um
    safety_factor: float = 0.8


@dataclass(frozen=True)
class AirParams:
    """Ambient medium (air) parameters."""
    n: float = 1.000


@dataclass(frozen=True)
class SimConfig:
    """
    Top-level simulation configuration container.

    Bundles all medium parameters with sweep / analysis settings
    from <simulation_modes> in the XML spec.
    """
    lambda_0: float = LAMBDA_0
    p_total:  float = P_TOTAL

    smf: SMF28Params = field(default_factory=SMF28Params)
    ncf: NCFParams   = field(default_factory=NCFParams)
    air: AirParams   = field(default_factory=AirParams)

    # Fixed-length analysis settings
    ncf_length_fixed: float = 1.0e-3   # 1.0 mm
    air_length_fixed: float = 3.0e-3   # 3.0 mm
    num_z_points:     int   = 1_000

    # Parameter sweep settings  (x = NCF length)
    sweep_x_min:  float = 0.1e-3   # 0.1 mm
    sweep_x_max:  float = 5.0e-3   # 5.0 mm
    sweep_x_step: float = 0.05e-3  # 0.05 mm


# Module-level default configuration
CFG = SimConfig()
