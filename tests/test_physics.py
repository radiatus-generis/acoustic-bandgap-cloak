"""
Physics, conditioning, adjoint gradient, and verifier tests for acoustic-bandgap-cloak-v1.
Runnable via: python3 -m unittest discover -s tests
"""
from __future__ import annotations

import unittest

import numpy as np

from src.adjoint import d4_eta_and_grad, eta_and_grad
from src.baselines import generate_concentric_baseline
from src.check import check_instance
from src.scattering import (
    assemble_scaled_system,
    assemble_system,
    bare_cylinder_sigma,
    evaluate_eta,
    scattering_cross_section,
)
from src.symmetry import D4OrbitSpec


def _far_field_pattern(c: np.ndarray, all_centers: np.ndarray, k: float, M: int, theta_obs: np.ndarray) -> np.ndarray:
    """Evaluate far-field scattering amplitude sum S(theta_obs) matching scattering_cross_section."""
    num_cyl = all_centers.shape[0]
    num_orders = 2 * M + 1
    orders = np.arange(-M, M + 1, dtype=int)
    c_mat = c.reshape(num_cyl, num_orders)
    phase_m = ((-1j) ** orders)[:, None] * np.exp(1j * orders[:, None] * theta_obs[None, :])
    local_pat = c_mat @ phase_m
    proj = all_centers[:, 0:1] * np.cos(theta_obs)[None, :] + all_centers[:, 1:2] * np.sin(theta_obs)[None, :]
    spatial_phase = np.exp(-1j * k * proj)
    return np.sum(local_pat * spatial_phase, axis=0)


class TestPhysics(unittest.TestCase):
    def test_single_cylinder_optical_theorem_and_energy_conservation(self) -> None:
        """Single sound-hard cylinder satisfies optical theorem sigma = -(4/k) Re(S(theta_inc))."""
        R_0 = 1.0
        a = 0.14
        M = 13
        empty_coords = np.empty((0, 2), dtype=np.float64)

        for k in (1.2, 1.8, 2.4):
            sig_bare = bare_cylinder_sigma(k, R_0, M)
            for theta_inc in (0.0, 0.73, 2.1):
                A_tilde, b_tilde, all_centers, s = assemble_scaled_system(
                    empty_coords, k, R_0, a, theta_inc, M
                )
                c = s * np.linalg.solve(A_tilde, b_tilde)
                sig_quad = scattering_cross_section(c, all_centers, k, M)
                S_fwd = _far_field_pattern(c, all_centers, k, M, np.array([theta_inc]))[0]
                sig_optical = float(-(4.0 / k) * np.real(S_fwd))

                self.assertAlmostEqual(sig_quad, sig_bare, places=11)
                self.assertAlmostEqual(sig_quad, sig_optical, places=11)

    def test_reciprocity_and_concentric_rotational_invariance(self) -> None:
        """Reciprocity under incident-angle reversal and rotational invariance of concentric rings."""
        R_0 = 1.0
        a = 0.14
        M = 11
        k = 1.8

        # Asymmetric 5-cylinder cluster for reciprocity check
        coords_asym = np.array([
            [1.6, 0.2],
            [0.3, 1.8],
            [-1.7, 0.4],
            [-0.5, -1.9],
            [1.4, -1.2],
        ], dtype=np.float64)

        theta_1 = 0.37
        theta_2 = 1.92
        A1, b1, centers1, s1 = assemble_scaled_system(coords_asym, k, R_0, a, theta_1, M)
        c1 = s1 * np.linalg.solve(A1, b1)
        S_21 = _far_field_pattern(c1, centers1, k, M, np.array([theta_2]))[0]
        sig_1 = scattering_cross_section(c1, centers1, k, M)

        A2, b2, centers2, s2 = assemble_scaled_system(coords_asym, k, R_0, a, theta_2 + np.pi, M)
        c2 = s2 * np.linalg.solve(A2, b2)
        S_12_rev = _far_field_pattern(c2, centers2, k, M, np.array([theta_1 + np.pi]))[0]

        A1_rev, b1_rev, centers1_rev, s1_rev = assemble_scaled_system(
            coords_asym, k, R_0, a, theta_1 + np.pi, M
        )
        c1_rev = s1_rev * np.linalg.solve(A1_rev, b1_rev)
        sig_1_rev = scattering_cross_section(c1_rev, centers1_rev, k, M)

        self.assertLess(abs(S_21 - S_12_rev), 1e-10)
        self.assertLess(abs(sig_1 - sig_1_rev), 1e-10)

        # Rotational invariance of concentric cylinder rings
        inst = {
            "id": "rot_test",
            "N": 12,
            "R_0": 1.0,
            "R_in": 1.35,
            "R_out": 2.6,
            "a": 0.14,
            "d_min": 0.32,
            "wavenumbers": [1.6],
            "incident_angles_rad": [0.0],
            "multipole_order_M": 11,
        }
        # Two concentric rings of 6 cylinders each -> 6-fold symmetry (pi/3)
        r1, r2 = 1.65, 2.25
        th = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        ring_2_6 = np.vstack([
            np.column_stack([r1 * np.cos(th), r1 * np.sin(th)]),
            np.column_stack([r2 * np.cos(th + np.pi / 6.0), r2 * np.sin(th + np.pi / 6.0)]),
        ])
        eta_ring0 = evaluate_eta(ring_2_6, inst)
        sym_angle = np.pi / 3.0
        rot_sym = np.array([
            [np.cos(sym_angle), -np.sin(sym_angle)],
            [np.sin(sym_angle), np.cos(sym_angle)],
        ])
        eta_sym = evaluate_eta(ring_2_6 @ rot_sym.T, inst)
        self.assertLess(abs(eta_ring0 - eta_sym), 1e-11)

        # Arbitrary rotation of both concentric baseline geometry and incident angle leaves sigma invariant
        ring_coords = generate_concentric_baseline(inst)
        eta_0 = evaluate_eta(ring_coords, inst)
        alpha = 0.61
        rot_arb = np.array([
            [np.cos(alpha), -np.sin(alpha)],
            [np.sin(alpha), np.cos(alpha)],
        ])
        inst_rot = dict(inst)
        inst_rot["incident_angles_rad"] = [alpha]
        eta_arb = evaluate_eta(ring_coords @ rot_arb.T, inst_rot)
        self.assertLess(abs(eta_0 - eta_arb), 1e-11)

    def test_preconditioning_equivalence_and_high_order_stability(self) -> None:
        """Unscaled vs symmetrically scaled systems agree at M=11; scaled remains stable at M=17."""
        rng = np.random.default_rng(7)
        N = 8
        radii = np.linspace(1.5, 2.4, N)
        angles = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False) + rng.uniform(-0.05, 0.05, size=N)
        coords = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

        k = 1.9
        R_0 = 1.0
        a = 0.13
        theta_inc = 0.35

        # M = 11 equivalence
        A, b, centers = assemble_system(coords, k, R_0, a, theta_inc, M=11)
        c_unscaled = np.linalg.solve(A, b)
        sig_unscaled = scattering_cross_section(c_unscaled, centers, k, M=11)

        A_tilde, b_tilde, centers_s, s = assemble_scaled_system(coords, k, R_0, a, theta_inc, M=11)
        c_scaled = s * np.linalg.solve(A_tilde, b_tilde)
        sig_scaled = scattering_cross_section(c_scaled, centers_s, k, M=11)

        rel_c_diff = np.linalg.norm(c_unscaled - c_scaled) / max(1e-12, np.linalg.norm(c_unscaled))
        rel_sig_diff = abs(sig_unscaled - sig_scaled) / max(1e-12, abs(sig_unscaled))
        self.assertLess(rel_c_diff, 1e-9)
        self.assertLess(rel_sig_diff, 1e-11)

        cond_unscaled_11 = np.linalg.cond(A)
        cond_scaled_11 = np.linalg.cond(A_tilde)
        self.assertLess(cond_scaled_11, cond_unscaled_11)

        # M = 17 high-order conditioning stability
        A_17, _, _ = assemble_system(coords, k, R_0, a, theta_inc, M=17)
        A_tilde_17, b_tilde_17, centers_17, s_17 = assemble_scaled_system(
            coords, k, R_0, a, theta_inc, M=17
        )
        cond_unscaled_17 = np.linalg.cond(A_17)
        cond_scaled_17 = np.linalg.cond(A_tilde_17)

        self.assertTrue(np.isfinite(cond_scaled_17))
        self.assertLess(cond_scaled_17, 1e6)
        self.assertLess(cond_scaled_17, cond_unscaled_17 * 1e-6)

        c_tilde_17 = np.linalg.solve(A_tilde_17, b_tilde_17)
        res_17 = np.linalg.norm(A_tilde_17 @ c_tilde_17 - b_tilde_17) / np.linalg.norm(b_tilde_17)
        self.assertLess(res_17, 1e-12)

        sig_17 = scattering_cross_section(s_17 * c_tilde_17, centers_17, k, M=17)
        A_tilde_15, b_tilde_15, centers_15, s_15 = assemble_scaled_system(
            coords, k, R_0, a, theta_inc, M=15
        )
        sig_15 = scattering_cross_section(s_15 * np.linalg.solve(A_tilde_15, b_tilde_15), centers_15, k, M=15)
        self.assertLess(abs(sig_17 - sig_15) / abs(sig_17), 1e-8)

    def test_adjoint_gradient_vs_fd_and_verifier_rejections(self) -> None:
        """Analytical Wirtinger-adjoint gradient matches central FD (<1e-7) and verifier rejects violations."""
        inst = {
            "id": "grad_and_check_test",
            "N": 6,
            "R_0": 1.0,
            "R_in": 1.35,
            "R_out": 2.60,
            "a": 0.14,
            "d_min": 0.32,
            "wavenumbers": [1.7, 2.0],
            "incident_angles_rad": [0.0, 0.45],
            "multipole_order_M": 11,
        }
        rng = np.random.default_rng(42)
        radii = np.linspace(1.55, 2.35, 6)
        angles = np.linspace(0.2, 5.2, 6) + rng.uniform(-0.05, 0.05, size=6)
        coords = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

        eta_val, grad_ana = eta_and_grad(coords, inst)
        eps = 1e-7
        grad_fd = np.zeros_like(coords)
        for i in range(coords.shape[0]):
            for d in range(2):
                c_plus = coords.copy()
                c_minus = coords.copy()
                c_plus[i, d] += eps
                c_minus[i, d] -= eps
                grad_fd[i, d] = (evaluate_eta(c_plus, inst) - evaluate_eta(c_minus, inst)) / (2.0 * eps)

        rel_err = float(np.linalg.norm(grad_ana - grad_fd) / max(1e-12, np.linalg.norm(grad_fd)))
        self.assertLess(rel_err, 1e-7)

        # Full-circle incident angles gradient check against FD
        inst_omni = dict(inst)
        inst_omni["incident_angles_rad"] = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False).tolist()
        eta_omni, grad_omni = eta_and_grad(coords, inst_omni)
        grad_omni_fd = np.zeros_like(coords)
        for i in range(coords.shape[0]):
            for d in range(2):
                c_plus = coords.copy()
                c_minus = coords.copy()
                c_plus[i, d] += eps
                c_minus[i, d] -= eps
                grad_omni_fd[i, d] = (evaluate_eta(c_plus, inst_omni) - evaluate_eta(c_minus, inst_omni)) / (2.0 * eps)
        rel_err_omni = float(np.linalg.norm(grad_omni - grad_omni_fd) / max(1e-12, np.linalg.norm(grad_omni_fd)))
        self.assertLess(rel_err_omni, 1e-7)

        tolerances = {
            "tol_geom": 1e-12,
            "tol_d4_symmetry": 1e-9,
            "multipole_convergence_rel_tol": 1e-6,
            "reported_eta_rel_tol": 1e-10,
        }

        # D4 fundamental-domain adjoint gradient vs FD
        d4_spec = D4OrbitSpec(n8=1, n_ax=1, n_diag=1)
        d4_inst = dict(inst)
        d4_inst["N"] = d4_spec.N
        d4_inst["incident_angles_rad"] = [0.0, np.pi / 8.0, np.pi / 4.0]
        u_d4 = np.array([1.75, 0.31, 2.25, 1.55], dtype=np.float64)
        _, grad_d4 = d4_eta_and_grad(u_d4, d4_spec, d4_inst)
        grad_d4_fd = np.zeros_like(u_d4)
        for i in range(u_d4.size):
            u_p = u_d4.copy()
            u_m = u_d4.copy()
            u_p[i] += eps
            u_m[i] -= eps
            grad_d4_fd[i] = (
                evaluate_eta(d4_spec.expand(u_p), d4_inst)
                - evaluate_eta(d4_spec.expand(u_m), d4_inst)
            ) / (2.0 * eps)
        rel_err_d4 = float(np.linalg.norm(grad_d4 - grad_d4_fd) / max(1e-12, np.linalg.norm(grad_d4_fd)))
        self.assertLess(rel_err_d4, 1e-7)

        # D4-symmetric N=8 cluster for verifier tests
        check_spec = D4OrbitSpec(n8=1, n_ax=0, n_diag=0)
        inst_d4_check = dict(inst)
        inst_d4_check["N"] = check_spec.N
        coords_d4 = check_spec.expand(np.array([1.85, 0.34], dtype=np.float64))
        eta_d4 = evaluate_eta(coords_d4, inst_d4_check)

        # Valid configuration passes and reports eta_16 and eta_pi2
        res = check_instance(coords_d4.tolist(), eta_d4, inst_d4_check, tolerances)
        self.assertTrue(res["valid"])
        self.assertIsNotNone(res["eta_omni"])
        self.assertAlmostEqual(res["eta_pi2"], evaluate_eta(coords_d4, dict(inst_d4_check, incident_angles_rad=[0.0])), places=10)

        # D4 symmetry violation rejection
        bad_sym = coords_d4.copy()
        bad_sym[0, 0] += 1e-4
        eta_bad_sym = evaluate_eta(bad_sym, inst_d4_check)
        with self.assertRaisesRegex(ValueError, "D4 symmetry violation"):
            check_instance(bad_sym.tolist(), eta_bad_sym, inst_d4_check, tolerances)

        # Inner radius violation
        bad_rin = coords_d4.copy()
        bad_rin[0] = bad_rin[0] / np.linalg.norm(bad_rin[0]) * (inst_d4_check["R_in"] - 1e-3)
        with self.assertRaisesRegex(ValueError, "Inner radius violation"):
            check_instance(bad_rin.tolist(), eta_d4, inst_d4_check, tolerances)

        # Outer radius violation
        bad_rout = coords_d4.copy()
        bad_rout[0] = bad_rout[0] / np.linalg.norm(bad_rout[0]) * (inst_d4_check["R_out"] + 1e-3)
        with self.assertRaisesRegex(ValueError, "Outer radius violation"):
            check_instance(bad_rout.tolist(), eta_d4, inst_d4_check, tolerances)

        # Pairwise separation violation
        bad_pair = coords_d4.copy()
        direction = bad_pair[1] - bad_pair[0]
        direction = direction / np.linalg.norm(direction)
        bad_pair[1] = bad_pair[0] + (inst_d4_check["d_min"] - 1e-3) * direction
        with self.assertRaisesRegex(ValueError, "Pairwise separation violation"):
            check_instance(bad_pair.tolist(), eta_d4, inst_d4_check, tolerances)

        # Multipole truncation unconverged violation (M=1)
        bad_m_inst = dict(inst_d4_check)
        bad_m_inst["multipole_order_M"] = 1
        eta_m1 = evaluate_eta(coords_d4, bad_m_inst)
        with self.assertRaisesRegex(ValueError, "unconverged"):
            check_instance(coords_d4.tolist(), eta_m1, bad_m_inst, tolerances)

        # Reported eta mismatch
        with self.assertRaisesRegex(ValueError, "disagrees"):
            check_instance(coords_d4.tolist(), eta_d4 + 1e-3, inst_d4_check, tolerances)

        # Non-finite or negative reported_eta rejection
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            check_instance(coords_d4.tolist(), -0.1, inst_d4_check, tolerances)
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            check_instance(coords_d4.tolist(), float("nan"), inst_d4_check, tolerances)

        # Shape mismatch rejection
        with self.assertRaisesRegex(ValueError, "Expected finite coordinates"):
            check_instance(coords_d4[:-1].tolist(), eta_d4, inst_d4_check, tolerances)

        # Trivial 0.9999 * baseline perturbation fails strict record-beating criterion
        inst_with_record = dict(inst_d4_check)
        inst_with_record["record_eta"] = 0.50
        base_eta = evaluate_eta(generate_concentric_baseline(inst_with_record), inst_with_record)
        res_base = check_instance(
            generate_concentric_baseline(inst_with_record).tolist(),
            base_eta,
            inst_with_record,
            tolerances,
        )
        self.assertTrue(res_base["valid"])
        self.assertFalse(res_base["beats_record"])
        # Even a 0.9999x rescaled / slightly perturbed eta cannot beat record_eta=0.50
        self.assertGreater(0.9999 * base_eta, inst_with_record["record_eta"])

        # Exact tie with record_eta does NOT satisfy strict record-beating (<)
        inst_tie = dict(inst_d4_check)
        inst_tie["record_eta"] = eta_d4
        res_tie = check_instance(coords_d4.tolist(), eta_d4, inst_tie, tolerances)
        self.assertFalse(res_tie["beats_record"])


if __name__ == "__main__":
    unittest.main()
