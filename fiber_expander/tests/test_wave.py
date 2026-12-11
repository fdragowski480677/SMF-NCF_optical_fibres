"""
test_wave.py
============
Tests of the wave-optics module (angular spectrum, any beam shape) and of
the physics corrections in the ABCD engine.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fiber_expander.core import (
    CFG, BeamSpec, FiberExpanderEngine, Grid, simulate,
)
from fiber_expander.core.engine import _overlap_integral
from fiber_expander.core.wave import _unnormalised_field, beam_quality


@pytest.fixture(scope="module")
def engine():
    return FiberExpanderEngine(CFG)


@pytest.fixture(scope="module")
def gauss_run():
    """Gaussian, x = 0.4 mm, 1.5 mm of air, unbounded glass (pure ABCD case)."""
    return simulate(CFG, BeamSpec(), ncf_length=0.4e-3, air_length=1.5e-3,
                    n_frames=60, boundary="none", n_images=2)


# ---------------------------------------------------------------------------
# Wave optics == ABCD for a Gaussian
# ---------------------------------------------------------------------------

class TestGaussianAgainstAbcd:
    def test_beam_radius_matches_abcd(self, gauss_run, engine):
        a = engine.propagate(0.4e-3, 1.5e-3, num_points=1500)
        zz = np.concatenate([a.ncf_zone.z, a.air_zone.z])
        ww = np.concatenate([a.ncf_zone.w, a.air_zone.w])
        w_ref = np.interp(gauss_run.z, zz, ww)
        assert np.max(np.abs(gauss_run.w_eff - w_ref) / w_ref) < 0.01

    def test_facet_power_transmission_is_one_minus_fresnel(self, gauss_run, engine):
        a = engine.propagate(0.4e-3, 1.5e-3)
        assert abs(gauss_run.T_facet - (1.0 - a.R_fresnel_ncf_air)) < 1e-3

    def test_numerical_return_loss_matches_analytic(self, gauss_run, engine):
        a = engine.propagate(0.4e-3, 1.5e-3)
        assert abs(gauss_run.return_loss_dB - a.return_loss_dB) < 0.05

    def test_power_conserved_in_free_glass(self):
        r = simulate(CFG, BeamSpec(), ncf_length=0.5e-3, air_length=0.0,
                     n_frames=30, boundary="none", n_images=2)
        assert abs(r.power[-1] - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Non-Gaussian beams
# ---------------------------------------------------------------------------

class TestBeamQuality:
    @pytest.mark.parametrize("spec,expected", [
        (BeamSpec(), (1.0, 1.0)),
        (BeamSpec("hg", m=1, n=0), (3.0, 1.0)),
        (BeamSpec("hg", m=2, n=1), (5.0, 3.0)),
        (BeamSpec("lg", p=0, l=1), (2.0, 2.0)),
        (BeamSpec("lg", p=1, l=2), (5.0, 5.0)),
    ])
    def test_m2_of_modes(self, spec, expected):
        g = Grid.make(512, CFG.smf.w0 / 4.0)
        E = _unnormalised_field(spec, g.X, g.Y, CFG.smf.w0, 0.0)
        m2x, m2y = beam_quality(E, g)
        assert m2x == pytest.approx(expected[0], rel=2e-3)
        assert m2y == pytest.approx(expected[1], rel=2e-3)

    def test_hg10_second_moment_growth_in_glass(self):
        """w_x^2(z) = w0x^2 + (M2 lambda z / (pi n w0x))^2 for an HG10 beam."""
        r = simulate(CFG, BeamSpec("hg", m=1), ncf_length=0.3e-3, air_length=0.0,
                     n_frames=40, boundary="none", n_images=2)
        w0x, m2 = r.wx[0], r.m2x
        n = CFG.ncf.n
        expected = w0x * np.sqrt(1.0 + (m2 * CFG.lambda_0 * r.z / (math.pi * n * w0x**2)) ** 2)
        assert np.max(np.abs(r.wx - expected) / expected) < 0.03

    def test_higher_order_beam_spreads_faster_than_gaussian(self):
        g = simulate(CFG, BeamSpec(), 0.3e-3, 1.0e-3, n_frames=30, boundary="none", n_images=2)
        h = simulate(CFG, BeamSpec("hg", m=2, n=2), 0.3e-3, 1.0e-3, n_frames=30,
                     boundary="none", n_images=2)
        assert h.w_eff[-1] / h.w_eff[0] > g.w_eff[-1] / g.w_eff[0]

    def test_offset_beam_keeps_power(self):
        r = simulate(CFG, BeamSpec(offset_x=10e-6, tilt_x=5e-3), 0.3e-3, 1.0e-3,
                     n_frames=30, boundary="none", n_images=2)
        assert abs(r.power[0] - 1.0) < 1e-9
        assert r.T_facet == pytest.approx(0.967, abs=0.005)


# ---------------------------------------------------------------------------
# Cladding / wall models
# ---------------------------------------------------------------------------

class TestCladding:
    def test_no_loss_when_beam_far_from_wall(self):
        for b in ("reflect", "absorb"):
            r = simulate(CFG, BeamSpec(), 0.3e-3, 0.5e-3, n_frames=30, boundary=b,
                         n_images=2)
            assert r.loss_clad < 1e-4

    def test_reflect_conserves_power_where_absorb_does_not(self):
        """x = 2 mm: the free beam (w ~ 130 um) is far wider than the 62.5 um rod."""
        a = simulate(CFG, BeamSpec(), 2.0e-3, 0.0, n_frames=80, boundary="absorb", n_images=2)
        r = simulate(CFG, BeamSpec(), 2.0e-3, 0.0, n_frames=80, boundary="reflect", n_images=2)
        assert a.power[-1] < 0.6
        assert r.power[-1] > 0.98

    def test_rejects_unknown_boundary(self):
        with pytest.raises(ValueError):
            simulate(CFG, BeamSpec(), 0.1e-3, 0.1e-3, boundary="mirror")


# ---------------------------------------------------------------------------
# CLI notation
# ---------------------------------------------------------------------------

class TestBeamSpecParse:
    def test_parse(self):
        assert BeamSpec.parse("gaussian").kind == "gaussian"
        assert BeamSpec.parse("lp11") == BeamSpec("hg", m=1, n=0)
        assert BeamSpec.parse("hg:2,3") == BeamSpec("hg", m=2, n=3)
        assert BeamSpec.parse("lg:1,-2") == BeamSpec("lg", p=1, l=-2)
        assert BeamSpec.parse("supergauss:6").order == 6

    @pytest.mark.parametrize("bad", ["nonsense", "hg:-1,0", "lg:-1,0", "hg:1"])
    def test_parse_rejects(self, bad):
        with pytest.raises(ValueError):
            BeamSpec.parse(bad)


# ---------------------------------------------------------------------------
# Corrections in the ABCD engine
# ---------------------------------------------------------------------------

class TestEngineCorrections:
    def test_far_field_divergence_independent_of_ncf_length(self, engine):
        """A flat interface keeps the waist radius -> same far-field angle for any x."""
        ref = engine.propagate(0.0).theta_FF
        for x in (0.2e-3, 0.75e-3, 2.0e-3):
            assert engine.propagate(x).theta_FF == pytest.approx(ref, rel=1e-12)

    def test_true_air_waist(self, engine):
        x = 0.75e-3
        r = engine.propagate(x)
        assert r.w0_air == pytest.approx(CFG.smf.w0, rel=1e-12)
        assert r.z_waist_air == pytest.approx(-x / CFG.ncf.n, rel=1e-12)

    def test_overlap_limits(self):
        lam = CFG.lambda_0
        assert _overlap_integral(5.2e-6, 5.2e-6, math.inf, lam, 1.444) == pytest.approx(1.0)
        w = 20e-6
        assert _overlap_integral(5.2e-6, w, math.inf, lam, 1.444) == pytest.approx(
            (2 * 5.2e-6 * w / (5.2e-6**2 + w**2)) ** 2)
        # curvature mismatch can only reduce the coupling
        assert _overlap_integral(5.2e-6, w, 1e-3, lam, 1.444) < _overlap_integral(
            5.2e-6, w, math.inf, lam, 1.444)

    def test_return_loss_grows_with_ncf_length(self, engine):
        rl = [engine.propagate(x).return_loss_dB for x in (0.0, 0.2e-3, 0.5e-3, 1.0e-3)]
        assert all(b > a for a, b in zip(rl, rl[1:]))
        assert rl[0] == pytest.approx(-10 * math.log10(((1.444 - 1) / (1.444 + 1)) ** 2))
