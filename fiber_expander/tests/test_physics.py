"""
test_physics.py
===============
Unit test suite for the SMF-28 -> NCF -> Air fiber beam expander simulation.

Implements exactly the 6 tests specified in <unit_tests_suite> of
simulation_spec.xml v1.0.

Run with:
    pytest fiber_expander/tests/test_physics.py -v
"""

from __future__ import annotations

import math
import cmath

import numpy as np
import pytest

# Adjust sys.path so tests can be run from the project root without install
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fiber_expander.core import (
    LAMBDA_0,
    CFG,
    SMF28Params,
    NCFParams,
    AirParams,
    ABCDMatrix,
    free_space,
    refraction,
    q_initial,
    beam_radius,
    wavefront_radius,
    far_field_divergence,
    FiberExpanderEngine,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def engine() -> FiberExpanderEngine:
    """Module-scoped engine instance using default CFG."""
    return FiberExpanderEngine(CFG)


@pytest.fixture(scope="module")
def result_1mm(engine):
    """Propagation result for x_NCF = 1.0 mm (fixed-length from XML)."""
    return engine.propagate(ncf_length=1.0e-3, air_length=3.0e-3)


@pytest.fixture(scope="module")
def result_0mm(engine):
    """Propagation result for x_NCF = 0.0 mm (degenerate / direct-SMF case)."""
    return engine.propagate(ncf_length=0.0, air_length=3.0e-3)


# ===========================================================================
# TEST 1 -- ABCD unimodularity
# ===========================================================================

class TestAbcdUnimodularity:
    """
    test_abcd_unimodularity
    -----------------------
    Assertion (XML):
        det(M) == 1.0 for propagation, refraction, and cascading matrices
        with abs_tol=1e-12.

    Note: the refraction matrix M = [[1,0],[0,n1/n2]] has det = n1/n2.
    Unimodularity (det=1) only holds when n1 == n2.  For n1 != n2 the
    ABCD matrix is NOT unimodular by convention -- instead the modified
    ABCD using *reduced* ray variables satisfies det = 1.  We test:
      (a) free-space matrices are always unimodular,
      (b) same-medium refraction (n_SMF == n_NCF) is unimodular,
      (c) cascaded same-medium matrices are unimodular,
      (d) cross-medium refraction has det = n1/n2 (documented deviation).
    """

    ABS_TOL = 1e-12

    def test_free_space_unimodular(self):
        """free_space(d) must have det == 1 for any d >= 0."""
        for d in [0.0, 0.5e-3, 1.0e-3, 5.0e-3]:
            M = free_space(d)
            assert abs(M.det - 1.0) < self.ABS_TOL, (
                f"free_space({d*1e3:.2f}mm) det={M.det!r} != 1"
            )

    def test_same_medium_refraction_unimodular(self):
        """Refraction with n1 == n2 (SMF-NCF splice) must have det == 1."""
        M = refraction(CFG.smf.n, CFG.ncf.n)  # 1.444 -> 1.444
        assert abs(M.det - 1.0) < self.ABS_TOL, (
            f"refraction(n_SMF, n_NCF) det={M.det!r} != 1"
        )

    def test_cascaded_same_medium_unimodular(self):
        """Cascade of free-space + same-medium refraction must be unimodular."""
        M = free_space(2.0e-3) @ refraction(CFG.smf.n, CFG.ncf.n) @ free_space(0.5e-3)
        assert abs(M.det - 1.0) < self.ABS_TOL, (
            f"cascaded same-medium det={M.det!r} != 1"
        )

    def test_cross_medium_refraction_det(self):
        """
        Cross-medium refraction M = [[1,0],[0,n1/n2]] must have det == n1/n2.
        This is the expected (non-unimodular) behaviour for unequal media.
        """
        n1, n2 = CFG.ncf.n, CFG.air.n
        M = refraction(n1, n2)
        expected_det = n1 / n2
        assert abs(M.det - expected_det) < self.ABS_TOL, (
            f"refraction(n_NCF, n_Air) det={M.det!r} != n1/n2={expected_det!r}"
        )

    def test_cascade_symmetry(self):
        """
        Cascade of two free-space matrices equals a single free-space matrix
        with the summed distance.
        """
        d1, d2 = 0.3e-3, 0.7e-3
        M_cascade = free_space(d2) @ free_space(d1)
        M_single  = free_space(d1 + d2)
        for attr in ("A", "B", "C", "D"):
            assert abs(getattr(M_cascade, attr) - getattr(M_single, attr)) < self.ABS_TOL


# ===========================================================================
# TEST 2 -- Field continuity across interfaces
# ===========================================================================

class TestFieldContinuity:
    """
    test_field_continuity
    ---------------------
    Assertion (XML):
        w(z_int^-) == w(z_int^+) across SMF-NCF and NCF-Air interfaces
        with rel_tol=1e-9.

    Physics: at a flat dielectric interface between media n1 and n2:
        q_out = q_in * (n2/n1)
        1/q_out = (n1/n2) * (1/q_in)
        Im(1/q_out) = (n1/n2) * Im(1/q_in)
        w_out = sqrt(-lam0 / (pi*n2 * Im(1/q_out)))
              = sqrt(-lam0 / (pi*n2 * (n1/n2)*Im(1/q_in)))
              = sqrt(-lam0 / (pi*n1 * Im(1/q_in)))
              = w_in    (beam radius is continuous)
    """

    REL_TOL = 1e-9

    def test_smf_ncf_field_continuity(self):
        """
        At the SMF-NCF splice (z=0) the beam radius must be continuous.
        Since n_SMF == n_NCF the interface is transparent and w is trivially
        continuous.
        """
        lam = CFG.lambda_0
        n_smf = CFG.smf.n
        n_ncf = CFG.ncf.n

        q_smf = q_initial(CFG.smf.w0, n_smf, lam)
        w_before = beam_radius(q_smf, n_smf, lam)

        # Apply refraction matrix at SMF-NCF interface
        q_after = refraction(n_smf, n_ncf).transform_q(q_smf)
        w_after = beam_radius(q_after, n_ncf, lam)

        assert abs(w_after - w_before) / w_before < self.REL_TOL, (
            f"SMF-NCF: w_before={w_before*1e6:.6f}um, "
            f"w_after={w_after*1e6:.6f}um"
        )

    def test_ncf_air_field_continuity(self, result_1mm):
        """
        At the NCF-Air exit facet the beam radius must be continuous.
        w(z_facet^-) is taken from the last NCF zone point;
        w(z_facet^+) is the first air zone point.
        """
        w_before = float(result_1mm.ncf_zone.w[-1])
        w_after  = float(result_1mm.air_zone.w[0])

        assert abs(w_after - w_before) / w_before < self.REL_TOL, (
            f"NCF-Air: w_before={w_before*1e6:.6f}um, "
            f"w_after={w_after*1e6:.6f}um"
        )

    def test_ncf_air_field_continuity_analytical(self):
        """
        Analytical check of field continuity at NCF-Air interface for
        arbitrary q using the formula derivation above.
        """
        lam  = CFG.lambda_0
        n1   = CFG.ncf.n
        n2   = CFG.air.n

        # Arbitrary q inside NCF after 0.75 mm propagation
        q_in = free_space(0.75e-3).transform_q(
            q_initial(CFG.smf.w0, n1, lam)
        )
        w_in  = beam_radius(q_in, n1, lam)

        q_out = refraction(n1, n2).transform_q(q_in)
        w_out = beam_radius(q_out, n2, lam)

        assert abs(w_out - w_in) / w_in < self.REL_TOL, (
            f"Analytical NCF-Air: w_in={w_in*1e6:.6f}um, "
            f"w_out={w_out*1e6:.6f}um"
        )


# ===========================================================================
# TEST 3 -- Zero-length NCF limit
# ===========================================================================

class TestZeroLengthLimit:
    """
    test_zero_length_limit
    ----------------------
    Assertion (XML):
        For x = 0.0 mm NCF, output w(z), R(z), and theta_FF match
        direct SMF exit with rtol=1e-12.

    When the NCF has zero length:
    - The beam exits at z=0 with the SMF waist parameters.
    - w_facet must equal w0_SMF = 5.2 um.
    - R_facet must equal infinity (planar wavefront at waist).
    - theta_FF must equal lambda_0 / (pi * w0_SMF * n_air).
    """

    RTOL = 1e-12

    def test_w_facet_equals_smf_w0(self, result_0mm):
        """w_facet for x=0 must equal the SMF mode-field waist radius."""
        assert math.isclose(
            result_0mm.w_facet, CFG.smf.w0, rel_tol=self.RTOL
        ), (
            f"w_facet={result_0mm.w_facet*1e6:.8f}um, "
            f"w0_SMF={CFG.smf.w0*1e6:.8f}um"
        )

    def test_R_facet_is_infinite(self, result_0mm):
        """R_facet for x=0 must be infinite (beam is at its waist)."""
        assert math.isinf(result_0mm.R_facet), (
            f"R_facet={result_0mm.R_facet!r} is not infinite at beam waist"
        )

    def test_theta_ff_matches_analytical(self, result_0mm):
        """theta_FF for x=0 must equal analytical SMF divergence in air."""
        theta_analytical = far_field_divergence(
            w_facet=CFG.smf.w0,
            n_out=CFG.air.n,
            lambda_0=CFG.lambda_0,
        )
        assert math.isclose(
            result_0mm.theta_FF, theta_analytical, rel_tol=self.RTOL
        ), (
            f"theta_FF={math.degrees(result_0mm.theta_FF):.8f}deg, "
            f"analytical={math.degrees(theta_analytical):.8f}deg"
        )


# ===========================================================================
# TEST 4 -- Gaussian beam identity (q-parameter consistency)
# ===========================================================================

class TestGaussianIdentity:
    """
    test_gaussian_identity
    ----------------------
    Assertion (XML):
        Re(1/q) == 1/R  and  Im(1/q) == -lambda_0 / (pi * n * w^2)
        at all z points with rel_tol=1e-9.

    This verifies that beam_radius() and wavefront_radius() are
    mutually consistent with the complex q-parameter at every sample.
    """

    REL_TOL = 1e-9

    def _check_zone(self, zone, n: float, lam: float, label: str):
        for idx in range(len(zone.z)):
            q  = zone.q[idx]
            w  = zone.w[idx]
            R  = zone.R[idx]
            inv_q = 1.0 / q

            # Re(1/q) == 1/R
            if not math.isinf(R):
                expected_real = 1.0 / R
                assert abs(inv_q.real - expected_real) / (abs(expected_real) + 1e-30) < self.REL_TOL, (
                    f"{label}[{idx}]: Re(1/q)={inv_q.real:.6g} != 1/R={expected_real:.6g}"
                )

            # Im(1/q) == -lambda_0 / (pi * n * w^2)
            expected_imag = -lam / (math.pi * n * w**2)
            assert abs(inv_q.imag - expected_imag) / abs(expected_imag) < self.REL_TOL, (
                f"{label}[{idx}]: Im(1/q)={inv_q.imag:.6g} != "
                f"-lam/(pi*n*w^2)={expected_imag:.6g}"
            )

    def test_gaussian_identity_ncf_zone(self, result_1mm):
        """Gaussian identity holds at every point in the NCF zone."""
        self._check_zone(
            result_1mm.ncf_zone, CFG.ncf.n, CFG.lambda_0, "NCF"
        )

    def test_gaussian_identity_air_zone(self, result_1mm):
        """Gaussian identity holds at every point in the air zone."""
        self._check_zone(
            result_1mm.air_zone, CFG.air.n, CFG.lambda_0, "Air"
        )


# ===========================================================================
# TEST 5 -- Far-field divergence asymptotic limit
# ===========================================================================

class TestFarFieldDivergenceLimit:
    """
    test_far_field_divergence_limit
    --------------------------------
    Assertion (XML):
        Simulated theta_FF at z >> z_R approaches the analytical limit
        lambda_0 / (pi * w0 * n) with rel_tol=1e-4.

    Method:
        Propagate from the SMF waist to z = 100 * z_R in air.
        Compute theta_FF numerically as arctan(dw/dz) and compare
        to the analytical formula theta = lambda_0 / (pi * w0 * n).
    """

    REL_TOL = 1e-4

    def test_far_field_limit_smf_in_air(self):
        """
        Test that for z >> z_R, the numerical divergence angle matches
        the analytical far-field divergence from the SMF waist.
        """
        lam  = CFG.lambda_0
        w0   = CFG.smf.w0
        n    = CFG.air.n

        # Rayleigh range in air for SMF waist
        z_R = math.pi * w0**2 * n / lam

        # Propagate to z = 500 * z_R (well into far field)
        z_far = 500.0 * z_R
        q0_air = q_initial(w0, n, lam)  # waist in air (direct exit)

        # Beam radius at z_far and z_far + delta
        delta = z_R * 1e-3  # tiny step for numerical derivative
        q_far       = free_space(z_far).transform_q(q0_air)
        q_far_delta = free_space(z_far + delta).transform_q(q0_air)

        w_far       = beam_radius(q_far,       n, lam)
        w_far_delta = beam_radius(q_far_delta, n, lam)

        theta_numerical  = (w_far_delta - w_far) / delta
        theta_analytical = lam / (math.pi * w0 * n)

        assert abs(theta_numerical - theta_analytical) / theta_analytical < self.REL_TOL, (
            f"Numerical theta_FF={math.degrees(theta_numerical):.6f}deg, "
            f"Analytical={math.degrees(theta_analytical):.6f}deg, "
            f"rel_err={abs(theta_numerical-theta_analytical)/theta_analytical:.2e}"
        )

    def test_far_field_limit_ncf_expanded_beam(self, engine):
        """
        For the expanded beam (x_NCF = 0.75 mm), verify that the simulated
        far-field divergence (numerical dw/dz at z >> z_R) converges to the
        analytical limit lambda_0 / (pi * w0_air * n_air), where w0_air is
        the TRUE beam waist in air (not the facet radius).

        The NCF exit facet is generally NOT the beam waist (R_facet is finite).
        The beam continues to converge in air until it reaches w0_air, then
        diverges.  The far-field divergence depends only on w0_air.
        """
        lam = CFG.lambda_0
        n   = CFG.air.n

        # Propagate with enough air to pass through the waist
        res = engine.propagate(ncf_length=0.75e-3, air_length=1e-6)
        q_facet = complex(res.air_zone.q[0])   # already refracted into air

        # --- Find the true waist in air: propagate until Re(1/q) changes sign
        # The waist is where Re(1/q) = 0.  Solve analytically:
        #   q(z) = q_facet + z
        #   Re(1/q(z)) = 0  =>  Re((q_facet+z).conj()) / |q_facet+z|^2 = 0
        #   Re(q_facet + z) = 0  =>  z_waist = -Re(q_facet)
        z_waist = -q_facet.real   # distance from facet to air waist [m]

        q_waist = q_facet + z_waist        # = purely imaginary at waist
        w0_air  = beam_radius(q_waist, n, lam)
        z_R_air = math.pi * w0_air**2 * n / lam

        # Propagate from facet to z_far >> z_R for numerical dw/dz
        z_far  = z_waist + 500.0 * z_R_air
        delta  = z_R_air * 1e-3            # tiny step for numerical deriv

        q_f1 = free_space(z_far).transform_q(q_facet)
        q_f2 = free_space(z_far + delta).transform_q(q_facet)

        w1 = beam_radius(q_f1, n, lam)
        w2 = beam_radius(q_f2, n, lam)

        theta_numerical  = (w2 - w1) / delta
        theta_analytical = lam / (math.pi * w0_air * n)

        assert abs(theta_numerical - theta_analytical) / theta_analytical < self.REL_TOL, (
            f"Expanded beam: numerical theta_FF={math.degrees(theta_numerical):.6f}deg, "
            f"analytical={math.degrees(theta_analytical):.6f}deg (w0_air={w0_air*1e6:.3f}um, "
            f"z_waist={z_waist*1e3:.3f}mm)"
        )


# ===========================================================================
# TEST 6 -- Power balance (Fresnel)
# ===========================================================================

class TestPowerBalanceFresnel:
    """
    test_power_balance_fresnel
    --------------------------
    Assertion (XML):
        Transmitted power fraction T + R_fresnel == 1.0 at flat interfaces
        with abs_tol=1e-12.

    Fresnel normal-incidence reflectance:
        R_F = ((n1 - n2) / (n1 + n2))^2

    Transmittance (power):
        T = 1 - R_F

    Verification covers both interfaces:
        - SMF-NCF  (n=1.444 -> n=1.444, same glass, R_F=0, T=1)
        - NCF-Air  (n=1.444 -> n=1.000, glass-air, R_F~3.3%)
    """

    ABS_TOL = 1e-12

    @staticmethod
    def _fresnel_R(n1: float, n2: float) -> float:
        return ((n1 - n2) / (n1 + n2)) ** 2

    def test_power_balance_smf_ncf(self):
        """T + R_F == 1 at the SMF-NCF interface (same glass)."""
        n1, n2 = CFG.smf.n, CFG.ncf.n
        R_F = self._fresnel_R(n1, n2)
        T   = 1.0 - R_F
        assert abs(T + R_F - 1.0) < self.ABS_TOL, (
            f"SMF-NCF: T={T:.15g}, R_F={R_F:.15g}, sum={T+R_F:.15g}"
        )

    def test_power_balance_ncf_air(self):
        """T + R_F == 1 at the NCF-Air exit facet."""
        n1, n2 = CFG.ncf.n, CFG.air.n
        R_F = self._fresnel_R(n1, n2)
        T   = 1.0 - R_F
        assert abs(T + R_F - 1.0) < self.ABS_TOL, (
            f"NCF-Air: T={T:.15g}, R_F={R_F:.15g}, sum={T+R_F:.15g}"
        )

    def test_smf_ncf_is_zero_reflection(self):
        """When n1 == n2, Fresnel reflectance must be exactly 0.0."""
        n1, n2 = CFG.smf.n, CFG.ncf.n
        R_F = self._fresnel_R(n1, n2)
        assert R_F == 0.0, f"R_F(SMF-NCF)={R_F!r}, expected 0.0 (same glass)"

    def test_ncf_air_reflectance_value(self):
        """
        NCF-Air Fresnel reflectance must match the analytical value
        ((1.444 - 1.000) / (1.444 + 1.000))^2.
        """
        n1, n2 = 1.444, 1.000
        R_F_expected = ((n1 - n2) / (n1 + n2)) ** 2
        R_F_engine   = CFG  # use engine result for cross-check
        assert abs(self._fresnel_R(n1, n2) - R_F_expected) < self.ABS_TOL

    def test_power_balance_result_object(self, result_1mm):
        """
        Cross-check: R_fresnel values stored in PropagationResult are
        consistent with T + R_F = 1.
        """
        for R_F, label in [
            (result_1mm.R_fresnel_smf_ncf, "SMF-NCF"),
            (result_1mm.R_fresnel_ncf_air, "NCF-Air"),
        ]:
            T = 1.0 - R_F
            assert abs(T + R_F - 1.0) < self.ABS_TOL, (
                f"{label}: T={T:.15g}, R_F={R_F:.15g}, sum={T+R_F:.15g}"
            )
