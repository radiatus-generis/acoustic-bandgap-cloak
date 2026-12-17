"""
Exact 2D cylindrical multipole scattering solver via Graf's addition theorem
for sound-hard (Neumann) cylinders (vectorized pair assembly).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.special import hankel1, h1vp, jvp


def mie_t_diag(k: float, radius: float, M: int) -> np.ndarray:
    """Neumann Mie T-matrix diagonal T_n = -J_n'(kR) / H_n^(1)'(kR), n = -M..M."""
    orders = np.arange(-M, M + 1, dtype=int)
    kr = k * radius
    return -jvp(orders, kr, n=1) / h1vp(orders, kr, n=1)


def bare_cylinder_sigma(k: float, R_0: float, M: int) -> float:
    """Exact total scattering cross-section of the isolated sound-hard core cylinder."""
    T0 = mie_t_diag(k, R_0, M)
    return float((4.0 / k) * np.sum(np.abs(T0) ** 2))


def diagonal_scale(T_all: np.ndarray, floor: float = 1e-300) -> np.ndarray:
    """Symmetric diagonal scaling s_{j,n} = max(sqrt(|T_{j,n}|), floor)."""
    return np.maximum(np.sqrt(np.abs(T_all)), floor)


def _assemble_system_impl(
    coords: np.ndarray,
    k: float,
    R_0: float,
    a: float,
    theta_inc: float,
    M: int,
    scaled: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble the Graf-addition linear system (unscaled or symmetrically scaled)."""
    coords = np.asarray(coords, dtype=np.float64)
    N = coords.shape[0]
    all_centers = np.vstack([np.zeros((1, 2), dtype=np.float64), coords])
    num_cyl = N + 1
    num_orders = 2 * M + 1
    dim = num_cyl * num_orders
    orders = np.arange(-M, M + 1, dtype=int)

    T_core = mie_t_diag(k, R_0, M)
    T_cloak = mie_t_diag(k, a, M)
    T_all = np.vstack([T_core[None, :], np.repeat(T_cloak[None, :], N, axis=0)])

    if scaled:
        s = diagonal_scale(T_all)
        row_scale = T_all / s
        col_scale = s
    else:
        s = np.ones_like(T_all, dtype=np.float64)
        row_scale = T_all
        col_scale = None

    nu_idx = (orders[None, :] - orders[:, None]) + 2 * M
    nu_vals = np.arange(-2 * M, 2 * M + 1, dtype=int)

    dx = all_centers[:, 0:1] - all_centers[None, :, 0]
    dy = all_centers[:, 1:2] - all_centers[None, :, 1]
    dist = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    j_idx, l_idx = np.where(~np.eye(num_cyl, dtype=bool))
    r_off = dist[j_idx, l_idx][:, None]
    phi_off = ang[j_idx, l_idx][:, None]

    h_off = hankel1(nu_vals[None, :], k * r_off) * np.exp(1j * phi_off * nu_vals[None, :])
    G_off = h_off[:, nu_idx]
    blocks = -row_scale[j_idx][:, :, None] * G_off
    if col_scale is not None:
        blocks = blocks * col_scale[l_idx][:, None, :]

    A_blocks = np.zeros((num_cyl, num_cyl, num_orders, num_orders), dtype=np.complex128)
    A_blocks[j_idx, l_idx] = blocks
    A = A_blocks.transpose(0, 2, 1, 3).reshape(dim, dim)
    A[np.arange(dim), np.arange(dim)] += 1.0

    d_hat = np.array([np.cos(theta_inc), np.sin(theta_inc)], dtype=np.float64)
    phase_center = np.exp(1j * k * (all_centers @ d_hat))
    i_pow = (1j) ** orders * np.exp(-1j * orders * theta_inc)
    b = (row_scale * phase_center[:, None] * i_pow[None, :]).reshape(dim)

    return A, b, all_centers, s.reshape(dim)


def assemble_system(
    coords: np.ndarray,
    k: float,
    R_0: float,
    a: float,
    theta_inc: float,
    M: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the Graf-addition linear system A * c = b for N cloak cylinders + core."""
    A, b, all_centers, _ = _assemble_system_impl(coords, k, R_0, a, theta_inc, M, scaled=False)
    return A, b, all_centers


def assemble_scaled_system(
    coords: np.ndarray,
    k: float,
    R_0: float,
    a: float,
    theta_inc: float,
    M: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the symmetrically scaled system A_tilde * c_tilde = b_tilde with c = s * c_tilde."""
    return _assemble_system_impl(coords, k, R_0, a, theta_inc, M, scaled=True)


def scattering_cross_section(
    c: np.ndarray,
    all_centers: np.ndarray,
    k: float,
    M: int,
    n_quad: int | None = None,
) -> float:
    """Exact far-field total scattering cross-section via periodic trapezoidal quadrature."""
    num_cyl = all_centers.shape[0]
    num_orders = 2 * M + 1
    orders = np.arange(-M, M + 1, dtype=int)
    c_mat = c.reshape(num_cyl, num_orders)

    if n_quad is None:
        max_r = float(np.max(np.linalg.norm(all_centers, axis=1)))
        n_quad = max(256, int(2 ** np.ceil(np.log2(max(64, 16 * (k * max_r + M + 4))))))

    theta = np.linspace(0.0, 2.0 * np.pi, n_quad, endpoint=False)
    ux = np.cos(theta)
    uy = np.sin(theta)

    phase_m = ((-1j) ** orders)[:, None] * np.exp(1j * orders[:, None] * theta[None, :])
    local_pat = c_mat @ phase_m

    proj = all_centers[:, 0:1] * ux[None, :] + all_centers[:, 1:2] * uy[None, :]
    spatial_phase = np.exp(-1j * k * proj)

    far_sum = np.sum(local_pat * spatial_phase, axis=0)
    f_sq = (2.0 / (np.pi * k)) * np.abs(far_sum) ** 2
    return float((2.0 * np.pi / n_quad) * np.sum(f_sq))


def evaluate_eta(coords: np.ndarray, instance: dict, M_override: int | None = None) -> float:
    """Compute frequency- and angle-averaged normalized scattering leakage eta."""
    coords = np.asarray(coords, dtype=np.float64)
    M = int(M_override if M_override is not None else instance["multipole_order_M"])
    R_0 = float(instance["R_0"])
    a = float(instance["a"])
    wavenumbers = [float(k) for k in instance["wavenumbers"]]
    angles = np.asarray(instance["incident_angles_rad"], dtype=np.float64)
    n_ang = len(angles)

    N = coords.shape[0]
    num_cyl = N + 1
    num_orders = 2 * M + 1
    dim = num_cyl * num_orders
    orders = np.arange(-M, M + 1, dtype=int)
    d_hats = np.column_stack([np.cos(angles), np.sin(angles)])
    i_pow = ((1j) ** orders)[:, None] * np.exp(-1j * orders[:, None] * angles[None, :])

    total_ratio = 0.0
    for k in wavenumbers:
        sig_bare = bare_cylinder_sigma(k, R_0, M)
        A_tilde, _, all_centers, s_flat = _assemble_system_impl(
            coords, k, R_0, a, float(angles[0]), M, scaled=True
        )
        lu, piv = lu_factor(A_tilde, check_finite=False)

        T_core = mie_t_diag(k, R_0, M)
        T_cloak = mie_t_diag(k, a, M)
        T_all = np.vstack([T_core[None, :], np.repeat(T_cloak[None, :], N, axis=0)])
        s = diagonal_scale(T_all)
        T_over_s = T_all / s
        phase_center = np.exp(1j * k * (all_centers @ d_hats.T))
        B_tilde = (T_over_s[:, :, None] * phase_center[:, None, :] * i_pow[None, :, :]).reshape(dim, n_ang)

        C_tilde = lu_solve((lu, piv), B_tilde, trans=0, check_finite=False)
        C = s_flat[:, None] * C_tilde

        max_r = float(np.max(np.linalg.norm(all_centers, axis=1)))
        n_quad = max(256, int(2 ** np.ceil(np.log2(max(64, 16 * (k * max_r + M + 4))))))
        theta = np.linspace(0.0, 2.0 * np.pi, n_quad, endpoint=False)
        ux = np.cos(theta)
        uy = np.sin(theta)
        phase_m = ((-1j) ** orders)[:, None] * np.exp(1j * orders[:, None] * theta[None, :])
        proj = all_centers[:, 0:1] * ux[None, :] + all_centers[:, 1:2] * uy[None, :]
        spatial_phase = np.exp(-1j * k * proj)

        C_mat = C.reshape(num_cyl, num_orders, n_ang)
        local_pat = np.matmul(C_mat.transpose(0, 2, 1), phase_m)
        far_sum = np.sum(local_pat * spatial_phase[:, None, :], axis=0)
        quad_w = (2.0 * np.pi / n_quad) * (2.0 / (np.pi * k))
        sigmas = quad_w * np.sum(np.abs(far_sum) ** 2, axis=1)
        total_ratio += float(np.sum(sigmas)) / sig_bare

    return float(total_ratio / (len(wavenumbers) * n_ang))
