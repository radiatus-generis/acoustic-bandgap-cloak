"""
D4 dihedral symmetry group utilities: fundamental-domain orbit parameterization,
exact chain-rule gradient pullback, and strict symmetry verification.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class D4OrbitSpec:
    """
    Parameterization of N = 8*n8 + 4*n_ax + 4*n_diag cylinders in the D4 fundamental domain:
      - n8 interior orbits (r, phi) with 0 < phi < pi/4 (8 cylinders each)
      - n_ax axis orbits (r) at phi = 0 (4 cylinders each)
      - n_diag diagonal orbits (r) at phi = pi/4 (4 cylinders each)
    Parameter vector u = [r_8 (n8), phi_8 (n8), r_ax (n_ax), r_diag (n_diag)].
    """

    n8: int
    n_ax: int
    n_diag: int

    @property
    def N(self) -> int:
        return 8 * self.n8 + 4 * self.n_ax + 4 * self.n_diag

    @property
    def num_params(self) -> int:
        return 2 * self.n8 + self.n_ax + self.n_diag

    def expand(self, u: np.ndarray) -> np.ndarray:
        """Map fundamental-domain parameter vector u to (N, 2) Cartesian coordinates."""
        u = np.asarray(u, dtype=np.float64)
        if u.shape != (self.num_params,):
            raise ValueError(f"Expected parameter vector of shape ({self.num_params},), got {u.shape}")

        blocks: list[np.ndarray] = []
        idx = 0
        if self.n8 > 0:
            r8 = u[idx : idx + self.n8]
            idx += self.n8
            phi8 = u[idx : idx + self.n8]
            idx += self.n8
            x = r8 * np.cos(phi8)
            y = r8 * np.sin(phi8)
            orbit8 = np.stack(
                [
                    np.column_stack([x, y]),
                    np.column_stack([x, -y]),
                    np.column_stack([-x, y]),
                    np.column_stack([-x, -y]),
                    np.column_stack([y, x]),
                    np.column_stack([y, -x]),
                    np.column_stack([-y, x]),
                    np.column_stack([-y, -x]),
                ],
                axis=1,
            ).reshape(-1, 2)
            blocks.append(orbit8)

        if self.n_ax > 0:
            rax = u[idx : idx + self.n_ax]
            idx += self.n_ax
            zeros = np.zeros_like(rax)
            orbit_ax = np.stack(
                [
                    np.column_stack([rax, zeros]),
                    np.column_stack([-rax, zeros]),
                    np.column_stack([zeros, rax]),
                    np.column_stack([zeros, -rax]),
                ],
                axis=1,
            ).reshape(-1, 2)
            blocks.append(orbit_ax)

        if self.n_diag > 0:
            rdiag = u[idx : idx + self.n_diag]
            s = rdiag / np.sqrt(2.0)
            orbit_diag = np.stack(
                [
                    np.column_stack([s, s]),
                    np.column_stack([s, -s]),
                    np.column_stack([-s, s]),
                    np.column_stack([-s, -s]),
                ],
                axis=1,
            ).reshape(-1, 2)
            blocks.append(orbit_diag)

        return np.vstack(blocks) if blocks else np.empty((0, 2), dtype=np.float64)

    def pullback_grad(self, u: np.ndarray, grad_xy: np.ndarray) -> np.ndarray:
        """Pull back Cartesian gradient (N, 2) to fundamental-domain parameter gradient."""
        u = np.asarray(u, dtype=np.float64)
        grad_xy = np.asarray(grad_xy, dtype=np.float64)
        if grad_xy.shape != (self.N, 2):
            raise ValueError(f"Expected grad_xy of shape ({self.N}, 2), got {grad_xy.shape}")

        grad_u = np.zeros(self.num_params, dtype=np.float64)
        p_idx = 0
        c_idx = 0

        if self.n8 > 0:
            r8 = u[p_idx : p_idx + self.n8]
            phi8 = u[p_idx + self.n8 : p_idx + 2 * self.n8]
            g8 = grad_xy[c_idx : c_idx + 8 * self.n8].reshape(self.n8, 8, 2)

            gx = (
                g8[:, 0, 0] + g8[:, 1, 0] - g8[:, 2, 0] - g8[:, 3, 0]
                + g8[:, 4, 1] - g8[:, 5, 1] + g8[:, 6, 1] - g8[:, 7, 1]
            )
            gy = (
                g8[:, 0, 1] - g8[:, 1, 1] + g8[:, 2, 1] - g8[:, 3, 1]
                + g8[:, 4, 0] + g8[:, 5, 0] - g8[:, 6, 0] - g8[:, 7, 0]
            )
            cos_p = np.cos(phi8)
            sin_p = np.sin(phi8)
            grad_u[p_idx : p_idx + self.n8] = gx * cos_p + gy * sin_p
            grad_u[p_idx + self.n8 : p_idx + 2 * self.n8] = r8 * (-gx * sin_p + gy * cos_p)
            p_idx += 2 * self.n8
            c_idx += 8 * self.n8

        if self.n_ax > 0:
            g_ax = grad_xy[c_idx : c_idx + 4 * self.n_ax].reshape(self.n_ax, 4, 2)
            grad_u[p_idx : p_idx + self.n_ax] = (
                g_ax[:, 0, 0] - g_ax[:, 1, 0] + g_ax[:, 2, 1] - g_ax[:, 3, 1]
            )
            p_idx += self.n_ax
            c_idx += 4 * self.n_ax

        if self.n_diag > 0:
            g_diag = grad_xy[c_idx : c_idx + 4 * self.n_diag].reshape(self.n_diag, 4, 2)
            inv_sqrt2 = 1.0 / np.sqrt(2.0)
            grad_u[p_idx : p_idx + self.n_diag] = inv_sqrt2 * (
                (g_diag[:, 0, 0] + g_diag[:, 0, 1])
                + (g_diag[:, 1, 0] - g_diag[:, 1, 1])
                + (-g_diag[:, 2, 0] + g_diag[:, 2, 1])
                + (-g_diag[:, 3, 0] - g_diag[:, 3, 1])
            )

        return grad_u


def default_d4_decompositions(N: int) -> list[D4OrbitSpec]:
    """Return candidate D4 orbit decompositions summing to N (must be divisible by 4)."""
    if N % 4 != 0:
        raise ValueError(f"D4 symmetry requires N divisible by 4, got N={N}")
    specs: list[D4OrbitSpec] = []
    if N % 8 == 0:
        specs.append(D4OrbitSpec(n8=N // 8, n_ax=0, n_diag=0))
        if N >= 16:
            specs.append(D4OrbitSpec(n8=N // 8 - 1, n_ax=1, n_diag=1))
            specs.append(D4OrbitSpec(n8=N // 8 - 1, n_ax=2, n_diag=0))
            specs.append(D4OrbitSpec(n8=N // 8 - 1, n_ax=0, n_diag=2))
    else:
        n8_max = (N - 4) // 8
        specs.append(D4OrbitSpec(n8=n8_max, n_ax=1, n_diag=0))
        specs.append(D4OrbitSpec(n8=n8_max, n_ax=0, n_diag=1))
        if n8_max >= 1:
            specs.append(D4OrbitSpec(n8=n8_max - 1, n_ax=2, n_diag=1))
            specs.append(D4OrbitSpec(n8=n8_max - 1, n_ax=1, n_diag=2))
    return specs


def check_d4_symmetry(coords: np.ndarray, tol: float = 1e-9) -> float:
    """
    Verify that coords (N, 2) is invariant under all 4 D4 reflections
    (x=0, y=0, y=x, y=-x) within tolerance `tol`.
    Returns the maximum orbit-pairing error across all 4 reflections.
    """
    coords = np.asarray(coords, dtype=np.float64)
    N = coords.shape[0]
    if N == 0:
        return 0.0

    reflections = [
        ("x=0", np.column_stack([-coords[:, 0], coords[:, 1]])),
        ("y=0", np.column_stack([coords[:, 0], -coords[:, 1]])),
        ("y=x", np.column_stack([coords[:, 1], coords[:, 0]])),
        ("y=-x", np.column_stack([-coords[:, 1], -coords[:, 0]])),
    ]

    max_err = 0.0
    for name, ref_coords in reflections:
        dist = np.linalg.norm(ref_coords[:, None, :] - coords[None, :, :], axis=-1)
        nearest_idx = np.argmin(dist, axis=1)
        nearest_dist = dist[np.arange(N), nearest_idx]
        err = float(np.max(nearest_dist))
        if len(np.unique(nearest_idx)) != N or err > tol:
            raise ValueError(
                f"D4 symmetry violation under reflection '{name}': "
                f"max_pair_err={err:.3e} (unique_matches={len(np.unique(nearest_idx))}/{N}, tol={tol:.3e})"
            )
        if err > max_err:
            max_err = err
    return max_err
