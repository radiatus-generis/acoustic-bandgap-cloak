"""
Vectorized analytical Wirtinger-adjoint gradient d(eta) / d(x_i, y_i) for exact 2D
Graf-addition multipole scattering, with built-in finite-difference self-test.
"""
from __future__ import annotations

import numpy as np
from scipy.special import hankel1, h1vp

from src.scattering import bare_cylinder_sigma, diagonal_scale, mie_t_diag


def eta_and_grad(coords: np.ndarray, instance: dict) -> tuple[float, np.ndarray]:
    """Evaluate leakage eta and exact analytical gradient grad_coords of shape (N, 2)."""
    coords = np.asarray(coords, dtype=np.float64)
    N = coords.shape[0]
    M = int(instance["multipole_order_M"])
    R_0 = float(instance["R_0"])
    a = float(instance["a"])
    wavenumbers = [float(k) for k in instance["wavenumbers"]]
    angles = [float(th) for th in instance["incident_angles_rad"]]

    num_cyl = N + 1
    num_orders = 2 * M + 1
    dim = num_cyl * num_orders
    orders = np.arange(-M, M + 1, dtype=int)
    nu_idx = (orders[None, :] - orders[:, None]) + 2 * M
    nu_vals = np.arange(-2 * M, 2 * M + 1, dtype=int)
    weight = 1.0 / (len(wavenumbers) * len(angles))

    all_centers = np.vstack([np.zeros((1, 2), dtype=np.float64), coords])
    dx = all_centers[:, 0:1] - all_centers[None, :, 0]
    dy = all_centers[:, 1:2] - all_centers[None, :, 1]
    dist = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    j_idx, l_idx = np.where(~np.eye(num_cyl, dtype=bool))
    r_off = dist[j_idx, l_idx][:, None]
    phi_off = ang[j_idx, l_idx][:, None]
    c_phi = np.cos(phi_off)
    s_phi = np.sin(phi_off)
    exp_nu = np.exp(1j * phi_off * nu_vals[None, :])
    inv_r = 1.0 / r_off

    max_r = float(np.max(np.linalg.norm(all_centers, axis=1)))
    total_eta = 0.0
    grad_total = np.zeros((N, 2), dtype=np.float64)

    for k in wavenumbers:
        sig_bare = bare_cylinder_sigma(k, R_0, M)
        T_cloak = mie_t_diag(k, a, M)
        T_core = mie_t_diag(k, R_0, M)
        T_all = np.vstack([T_core[None, :], np.repeat(T_cloak[None, :], N, axis=0)])
        s = diagonal_scale(T_all)
        s_flat = s.reshape(dim)
        T_over_s = T_all / s
        T_over_s_j = T_over_s[j_idx][:, :, None]
        s_l = s[l_idx][:, None, :]

        h_raw = hankel1(nu_vals[None, :], k * r_off) * exp_nu
        hp_raw = h1vp(nu_vals[None, :], k * r_off, n=1) * exp_nu

        G_off = h_raw[:, nu_idx]
        A_blocks = np.zeros((num_cyl, num_cyl, num_orders, num_orders), dtype=np.complex128)
        A_blocks[j_idx, l_idx] = -T_over_s_j * G_off * s_l
        A_tilde = A_blocks.transpose(0, 2, 1, 3).reshape(dim, dim)
        A_tilde[np.arange(dim), np.arange(dim)] += 1.0
        AH_tilde = A_tilde.conj().T

        dg_dx_vals = k * hp_raw * c_phi - (1j * nu_vals[None, :] * inv_r) * h_raw * s_phi
        dg_dy_vals = k * hp_raw * s_phi + (1j * nu_vals[None, :] * inv_r) * h_raw * c_phi
        dA_tilde_dx_off = -T_over_s_j * dg_dx_vals[:, nu_idx] * s_l
        dA_tilde_dy_off = -T_over_s_j * dg_dy_vals[:, nu_idx] * s_l

        n_quad = max(256, int(2 ** np.ceil(np.log2(max(64, 16 * (k * max_r + M + 4))))))
        theta = np.linspace(0.0, 2.0 * np.pi, n_quad, endpoint=False)
        ux = np.cos(theta)
        uy = np.sin(theta)
        quad_w = (2.0 * np.pi / n_quad) * (2.0 / (np.pi * k))
        phase_m = ((-1j) ** orders)[:, None] * np.exp(1j * orders[:, None] * theta[None, :])
        proj = all_centers[:, 0:1] * ux[None, :] + all_centers[:, 1:2] * uy[None, :]
        spatial_phase = np.exp(-1j * k * proj)
        scale = weight / sig_bare

        for theta_inc in angles:
            d_hat = np.array([np.cos(theta_inc), np.sin(theta_inc)], dtype=np.float64)
            phase_center = np.exp(1j * k * (all_centers @ d_hat))
            i_pow = (1j) ** orders * np.exp(-1j * orders * theta_inc)
            b_tilde = (T_over_s * phase_center[:, None] * i_pow[None, :]).reshape(dim)

            c_tilde = np.linalg.solve(A_tilde, b_tilde)
            c_tilde_mat = c_tilde.reshape(num_cyl, num_orders)
            c_mat = s * c_tilde_mat

            local_pat = c_mat @ phase_m
            S = np.sum(local_pat * spatial_phase, axis=0)
            sigma = float(quad_w * np.sum(np.abs(S) ** 2))
            total_eta += weight * (sigma / sig_bare)

            dsigma_dc_conj = quad_w * (
                (np.conj(spatial_phase) * S[None, :]) @ np.conj(phase_m).T
            ).reshape(-1)
            lam_tilde = np.linalg.solve(AH_tilde, s_flat * dsigma_dc_conj)
            lam_tilde_mat = lam_tilde.reshape(num_cyl, num_orders)

            term_j = local_pat[1:, :] * spatial_phase[1:, :]
            dS_dx = (-1j * k * ux[None, :]) * term_j
            dS_dy = (-1j * k * uy[None, :]) * term_j
            grad_explicit_x = 2.0 * quad_w * np.real(np.sum(np.conj(S)[None, :] * dS_dx, axis=1))
            grad_explicit_y = 2.0 * quad_w * np.real(np.sum(np.conj(S)[None, :] * dS_dy, axis=1))

            b_tilde_cloak = b_tilde.reshape(num_cyl, num_orders)[1:, :]
            adj_rhs_x = np.sum(np.conj(lam_tilde_mat[1:, :]) * (1j * k * np.cos(theta_inc)) * b_tilde_cloak, axis=1)
            adj_rhs_y = np.sum(np.conj(lam_tilde_mat[1:, :]) * (1j * k * np.sin(theta_inc)) * b_tilde_cloak, axis=1)

            lam_tilde_j = np.conj(lam_tilde_mat[j_idx])
            c_tilde_l = c_tilde_mat[l_idx]
            dot_x = np.real(np.einsum("pn,pnm,pm->p", lam_tilde_j, dA_tilde_dx_off, c_tilde_l))
            dot_y = np.real(np.einsum("pn,pnm,pm->p", lam_tilde_j, dA_tilde_dy_off, c_tilde_l))

            adj_mat_x = np.zeros(N, dtype=np.float64)
            adj_mat_y = np.zeros(N, dtype=np.float64)
            mask_j = j_idx >= 1
            mask_l = l_idx >= 1
            np.add.at(adj_mat_x, j_idx[mask_j] - 1, dot_x[mask_j])
            np.add.at(adj_mat_y, j_idx[mask_j] - 1, dot_y[mask_j])
            np.add.at(adj_mat_x, l_idx[mask_l] - 1, -dot_x[mask_l])
            np.add.at(adj_mat_y, l_idx[mask_l] - 1, -dot_y[mask_l])

            grad_total[:, 0] += scale * (grad_explicit_x - 2.0 * (adj_mat_x - np.real(adj_rhs_x)))
            grad_total[:, 1] += scale * (grad_explicit_y - 2.0 * (adj_mat_y - np.real(adj_rhs_y)))

    return float(total_eta), grad_total


def verify_gradient_fd(eps: float = 1e-7) -> float:
    """Self-test comparing analytical Wirtinger gradient against central finite differences."""
    from src.scattering import evaluate_eta

    test_inst = {
        "N": 5,
        "R_0": 1.0,
        "R_in": 1.35,
        "R_out": 2.60,
        "a": 0.14,
        "d_min": 0.32,
        "wavenumbers": [1.75, 2.05],
        "incident_angles_rad": [0.0, 0.42],
        "multipole_order_M": 5,
    }
    rng = np.random.default_rng(42)
    radii = np.linspace(1.55, 2.35, 5)
    angles = np.linspace(0.1, 5.4, 5) + rng.uniform(-0.08, 0.08, size=5)
    coords = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    _, grad_ana = eta_and_grad(coords, test_inst)
    grad_fd = np.zeros_like(coords)
    for i in range(coords.shape[0]):
        for d in range(2):
            c_plus = coords.copy()
            c_minus = coords.copy()
            c_plus[i, d] += eps
            c_minus[i, d] -= eps
            grad_fd[i, d] = (evaluate_eta(c_plus, test_inst) - evaluate_eta(c_minus, test_inst)) / (2.0 * eps)

    rel_err = float(np.linalg.norm(grad_ana - grad_fd) / max(1e-12, np.linalg.norm(grad_fd)))
    print(f"Adjoint vs FD relative error: {rel_err:.3e}")
    assert rel_err < 1e-7, f"Gradient mismatch: {rel_err}"
    return rel_err


if __name__ == "__main__":
    verify_gradient_fd()
