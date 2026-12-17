"""
Multi-start analytical-adjoint L-BFGS-B challenger optimizer in polar coordinates
(r_i, phi_i), with smooth penalty continuation, feasibility projection polish,
and incremental checkpoint saving after every tier.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adjoint import eta_and_grad
from src.baselines import generate_concentric_baseline
from src.scattering import evaluate_eta


def polar_to_cart(u: np.ndarray, N: int) -> np.ndarray:
    r = u[:N]
    phi = u[N:]
    return np.column_stack([r * np.cos(phi), r * np.sin(phi)])


def project_feasible(coords: np.ndarray, R_in: float, R_out: float, d_min: float, iters: int = 80) -> np.ndarray:
    """Alternating projection onto annular shell [R_in, R_out] and pairwise distance >= d_min + 1e-8."""
    pts = coords.copy()
    target = d_min + 1e-8
    N = pts.shape[0]
    for _ in range(iters):
        moved = False
        for i in range(N):
            for j in range(i + 1, N):
                delta = pts[i] - pts[j]
                d = float(np.hypot(delta[0], delta[1]))
                if d < target:
                    moved = True
                    direction = np.array([1.0, 0.0]) if d < 1e-12 else delta / d
                    push = 0.5 * (target - d) * direction
                    pts[i] += push
                    pts[j] -= push
        r = np.linalg.norm(pts, axis=1)
        r_clamped = np.clip(r, R_in + 1e-9, R_out - 1e-9)
        scale = np.where(r > 1e-12, r_clamped / np.maximum(r, 1e-12), 1.0)
        pts *= scale[:, None]
        if not moved:
            break
    return pts


def separation_penalty_and_grad(coords: np.ndarray, target_d: float, weight: float) -> tuple[float, np.ndarray]:
    """Smooth C^2 cubic-hinge penalty for pairwise distances below target_d."""
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)

    viol = np.maximum(0.0, target_d - dist)
    pen = 0.5 * weight * float(np.sum(viol ** 3)) / 3.0

    mask = viol > 0.0
    coeff = np.zeros_like(dist)
    coeff[mask] = -0.5 * weight * (viol[mask] ** 2) / dist[mask]
    grad = np.sum(coeff[:, :, None] * diff, axis=1)
    return pen, grad


def optimize_instance(instance: dict, restarts: int, seed: int) -> tuple[np.ndarray, float]:
    N = int(instance["N"])
    R_in = float(instance["R_in"])
    R_out = float(instance["R_out"])
    d_min = float(instance["d_min"])
    rng = np.random.default_rng(seed)

    bounds = [(R_in, R_out)] * N + [(None, None)] * N

    base_coords = generate_concentric_baseline(instance)
    init_pool = [base_coords]
    for s in range(restarts - 1):
        if s < restarts // 2:
            jitter = rng.normal(0.0, 0.10, size=(N, 2))
            cand = project_feasible(base_coords + jitter, R_in, R_out, d_min, iters=30)
            init_pool.append(cand)
        else:
            r = rng.uniform(R_in + 0.02, R_out - 0.02, size=N)
            phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
            cand = project_feasible(np.column_stack([r * np.cos(phi), r * np.sin(phi)]), R_in, R_out, d_min, iters=50)
            init_pool.append(cand)

    best_coords = base_coords.copy()
    best_eta = evaluate_eta(best_coords, instance)
    print(f"  [init] baseline eta = {best_eta:.10f}", flush=True)

    stages = [
        (d_min + 2e-3, 5e3, 120, 1e-10, 1e-6),
        (d_min + 1e-5, 5e4, 150, 1e-11, 1e-7),
        (d_min + 1e-7, 5e5, 200, 1e-12, 1e-8),
    ]

    t0 = time.time()
    for idx, c0 in enumerate(init_pool):
        r0 = np.clip(np.linalg.norm(c0, axis=1), R_in, R_out)
        phi0 = np.arctan2(c0[:, 1], c0[:, 0])
        u = np.concatenate([r0, phi0])

        for target_d, pen_w, maxiter, ftol, gtol in stages:
            def obj_and_grad(u_vec: np.ndarray) -> tuple[float, np.ndarray]:
                coords = polar_to_cart(u_vec, N)
                eta_val, grad_xy = eta_and_grad(coords, instance)
                pen_val, grad_pen = separation_penalty_and_grad(coords, target_d, pen_w)
                g_xy = grad_xy + grad_pen

                r_vec = u_vec[:N]
                phi_vec = u_vec[N:]
                cos_p = np.cos(phi_vec)
                sin_p = np.sin(phi_vec)

                grad_r = g_xy[:, 0] * cos_p + g_xy[:, 1] * sin_p
                grad_phi = r_vec * (-g_xy[:, 0] * sin_p + g_xy[:, 1] * cos_p)
                return eta_val + pen_val, np.concatenate([grad_r, grad_phi])

            res = minimize(
                obj_and_grad,
                u,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol},
            )
            u = res.x

        cand_coords = project_feasible(polar_to_cart(u, N), R_in, R_out, d_min)
        radii = np.linalg.norm(cand_coords, axis=1)
        diff = cand_coords[:, None, :] - cand_coords[None, :, :]
        pdist = np.linalg.norm(diff, axis=-1)
        min_pair = float(np.min(pdist[np.triu_indices(N, k=1)]))

        if np.min(radii) >= R_in - 1e-13 and np.max(radii) <= R_out + 1e-13 and min_pair >= d_min:
            cand_eta = evaluate_eta(cand_coords, instance)
            if cand_eta < best_eta:
                best_eta = cand_eta
                best_coords = cand_coords
                print(
                    f"  [restart {idx + 1}/{restarts} | {time.time() - t0:.1f}s] "
                    f"new best eta = {best_eta:.10f} (min_pair={min_pair:.6f})",
                    flush=True,
                )
        if (idx + 1) % 4 == 0 or (idx + 1) == restarts:
            print(f"  ... completed {idx + 1}/{restarts} restarts ({time.time() - t0:.1f}s)", flush=True)

    # Tight local polish on the winning candidate
    r_best = np.clip(np.linalg.norm(best_coords, axis=1), R_in, R_out)
    phi_best = np.arctan2(best_coords[:, 1], best_coords[:, 0])
    u_best = np.concatenate([r_best, phi_best])

    def polish_obj_and_grad(u_vec: np.ndarray) -> tuple[float, np.ndarray]:
        coords = polar_to_cart(u_vec, N)
        eta_val, grad_xy = eta_and_grad(coords, instance)
        pen_val, grad_pen = separation_penalty_and_grad(coords, d_min + 1e-7, 5e5)
        g_xy = grad_xy + grad_pen
        r_vec = u_vec[:N]
        phi_vec = u_vec[N:]
        cos_p = np.cos(phi_vec)
        sin_p = np.sin(phi_vec)
        grad_r = g_xy[:, 0] * cos_p + g_xy[:, 1] * sin_p
        grad_phi = r_vec * (-g_xy[:, 0] * sin_p + g_xy[:, 1] * cos_p)
        return eta_val + pen_val, np.concatenate([grad_r, grad_phi])

    res_polish = minimize(
        polish_obj_and_grad,
        u_best,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-10},
    )
    polish_coords = project_feasible(polar_to_cart(res_polish.x, N), R_in, R_out, d_min)
    radii_p = np.linalg.norm(polish_coords, axis=1)
    diff_p = polish_coords[:, None, :] - polish_coords[None, :, :]
    pdist_p = np.linalg.norm(diff_p, axis=-1)
    min_pair_p = float(np.min(pdist_p[np.triu_indices(N, k=1)]))
    if np.min(radii_p) >= R_in - 1e-13 and np.max(radii_p) <= R_out + 1e-13 and min_pair_p >= d_min:
        polish_eta = evaluate_eta(polish_coords, instance)
        if polish_eta < best_eta:
            best_eta = polish_eta
            best_coords = polish_coords
            print(
                f"  [polish | {time.time() - t0:.1f}s] "
                f"polished eta = {best_eta:.10f} (min_pair={min_pair_p:.6f})",
                flush=True,
            )

    return best_coords, best_eta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-start L-BFGS-B challenger.")
    parser.add_argument("--instances", default=Path("instances.json"), type=Path)
    parser.add_argument("--restarts", default=32, type=int)
    parser.add_argument("--seed", default=20261214, type=int)
    parser.add_argument("--out", default=Path("challenger_submission.json"), type=Path)
    parser.add_argument("--overwrite", action="store_true", help="Re-optimize all instances even if already in --out.")
    args = parser.parse_args()

    inst_doc = json.loads(args.instances.read_text(encoding="utf-8"))
    solutions = {}
    if args.out.exists() and not args.overwrite:
        solutions = json.loads(args.out.read_text(encoding="utf-8")).get("solutions", {})

    for inst in inst_doc["instances"]:
        if inst["id"] in solutions:
            print(f"=== Skipping {inst['id']} (already in {args.out}) ===", flush=True)
            continue
        print(f"=== Optimizing {inst['id']} (N={inst['N']}, restarts={args.restarts}) ===", flush=True)
        coords, eta_val = optimize_instance(inst, restarts=args.restarts, seed=args.seed)
        diff = coords[:, None, :] - coords[None, :, :]
        pdist = np.linalg.norm(diff, axis=-1)
        min_pair = float(np.min(pdist[np.triu_indices(inst["N"], k=1)]))
        radii = np.linalg.norm(coords, axis=1)

        solutions[inst["id"]] = {
            "coordinates": coords.tolist(),
            "reported_eta": eta_val,
            "metrics": {
                "min_radius": float(np.min(radii)),
                "max_radius": float(np.max(radii)),
                "min_pair_dist": min_pair,
            },
        }
        out_doc = {
            "benchmark_id": inst_doc["benchmark_id"],
            "solver_name": "wirtinger-adjoint-lbfgsb",
            "attribution": "Demetrio Belenky | Independent researcher | radiatus-generis | solver",
            "solutions": solutions,
        }
        args.out.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")

    print("=== Done ===", flush=True)


if __name__ == "__main__":
    main()
