"""Core physics: parameters, ABCD / q-parameter engine, scalar wave propagation."""

from .parameters import (
    LAMBDA_0, K_0, P_TOTAL,
    MediumParams, SMF28Params, NCFParams, AirParams, SimConfig, CFG,
)
from .abcd import (
    ABCDMatrix, free_space, refraction, q_initial, beam_radius,
    wavefront_radius, far_field_divergence, peak_intensity,
)
from .engine import (
    FiberExpanderEngine, PropagationResult, SweepResult, ZoneProfile,
)
from .wave import BeamSpec, WaveResult, Grid, simulate, auto_grid

__all__ = [
    "LAMBDA_0", "K_0", "P_TOTAL", "MediumParams", "SMF28Params", "NCFParams",
    "AirParams", "SimConfig", "CFG",
    "ABCDMatrix", "free_space", "refraction", "q_initial", "beam_radius",
    "wavefront_radius", "far_field_divergence", "peak_intensity",
    "FiberExpanderEngine", "PropagationResult", "SweepResult", "ZoneProfile",
    "BeamSpec", "WaveResult", "Grid", "simulate", "auto_grid",
]
