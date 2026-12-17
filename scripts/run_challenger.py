"""
Multi-start analytical-adjoint L-BFGS-B challenger optimizer in the D4
fundamental domain, with smooth penalty continuation, D4-preserving
feasibility projection polish, and incremental checkpoint saving after every tier.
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
from src.symmetry import D4OrbitSpec, default_d4_decompositions


def project_feasible_d4(
    u: np.ndarray,
    spec: D4OrbitSpec,
    R_in: float,
    R_out: float,
    d_min: float,
    iters: int = 120,
) -> np.ndarray:
    """D4-preserving Jacobi projection onto [R_in, R_out] and pairwise distance >= d_min + 1e-8."""
    u = u.copy()
    target = d_min + 1e-8
    n8, n_ax, n_diag = spec.n8, spec.n_ax, spec.n_diag

    for _ in range(iters):
        coords = spec.expand(u)
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)

        viol = np.maximum(0.0, target - dist)
        if float(np.max(viol)) == 0.0:
            break

        safe_dist = np.maximum(dist, 1e-12)
        coeff = 0.25 * viol / safe_dist
        disp = np.sum(coeff[:, :, None] * diff, axis=1)

        du = spec.pullback_grad(u, disp)
        if n8 > 0:
            r8 = np.maximum(u[:n8], 1e-6)
            du[:n8] /= 8.0
            du[n8 : 2 * n8] /= 8.0 * (r8 ** 2)
        if n_ax > 0:
            du[2 * n8 : 2 * n8 + n_ax] /= 4.0
        if n_diag > 0:
            du[2 * n8 + n_ax :] /= 4.0

        u += du
        if n8 > 0:
            u[:n8] = np.clip(u[:n8], R_in + 1e-9, R_out - 1e-9)
            u[n8 : 2 * n8] = np.clip(u[n8 : 2 * n8], 1e-4, np.pi / 4.0 - 1e-4)
        if n_ax + n_diag > 0:
            u[2 * n8 :] = np.clip(u[2 * n8 :], R_in + 1e-9, R_out - 1e-9)

    return u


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


def _d4_bounds(spec: D4OrbitSpec, R_in: float, R_out: float) -> list[tuple[float, float]]:
    return (
        [(R_in, R_out)] * spec.n8
        + [(1e-4, np.pi / 4.0 - 1e-4)] * spec.n8
        + [(R_in, R_out)] * (spec.n_ax + spec.n_diag)
    )


def _sample_d4_init(
    spec: D4OrbitSpec,
    R_in: float,
    R_out: float,
    d_min: float,
    rng: np.random.Generator,
) -> np.ndarray:
    r8 = rng.uniform(R_in + 0.03, R_out - 0.03, size=spec.n8)
    phi8 = rng.uniform(0.08, np.pi / 4.0 - 0.08, size=spec.n8)
    r_rem = rng.uniform(R_in + 0.03, R_out - 0.03, size=spec.n_ax + spec.n_diag)
    u0 = np.concatenate([r8, phi8, r_rem])
    return project_feasible_d4(u0, spec, R_in, R_out, d_min, iters=120)


def _is_feasible(coords: np.ndarray, R_in: float, R_out: float, d_min: float) -> tuple[bool, float]:
    radii = np.linalg.norm(coords, axis=1)
    diff = coords[:, None, :] - coords[None, :, :]
    pdist = np.linalg.norm(diff, axis=-1)
    min_pair = float(np.min(pdist[np.triu_indices(coords.shape[0], k=1)]))
    ok = bool(np.min(radii) >= R_in - 1e-13 and np.max(radii) <= R_out + 1e-13 and min_pair >= d_min)
    return ok, min_pair


def optimize_instance(instance: dict, restarts: int, seed: int) -> tuple[np.ndarray, float]:
    N = int(instance["N"])
    R_in = float(instance["R_in"])
    R_out = float(instance["R_out"])
    d_min = float(instance["d_min"])
    rng = np.random.default_rng(seed)

    specs = default_d4_decompositions(N)

    base_coords = generate_concentric_baseline(instance)
    best_coords = base_coords.copy()
    best_eta = evaluate_eta(best_coords, instance)
    best_spec: D4OrbitSpec | None = None
    best_u: np.ndarray | None = None
    print(f"  [init] baseline eta = {best_eta:.10f}", flush=True)

    stages = [
        (d_min + 2e-3, 5e3, 120, 1e-10, 1e-6),
        (d_min + 1e-5, 5e4, 150, 1e-11, 1e-7),
        (d_min + 1e-7, 5e5, 200, 1e-12, 1e-8),
    ]

    t0 = time.time()
    for idx in range(restarts):
        spec = specs[idx % len(specs)]
        bounds = _d4_bounds(spec, R_in, R_out)
        u = _sample_d4_init(spec, R_in, R_out, d_min, rng)

        for target_d, pen_w, maxiter, ftol, gtol in stages:
            def obj_and_grad(u_vec: np.ndarray, _spec: D4OrbitSpec = spec, _td: float = target_d, _pw: float = pen_w) -> tuple[float, np.ndarray]:
                coords = _spec.expand(u_vec)
                eta_val, grad_xy = eta_and_grad(coords, instance)
                pen_val, grad_pen = separation_penalty_and_grad(coords, _td, _pw)
                grad_u = _spec.pullback_grad(u_vec, grad_xy + grad_pen)
                return eta_val + pen_val, grad_u

            res = minimize(
                obj_and_grad,
                u,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol},
            )
            u = res.x

        u = project_feasible_d4(u, spec, R_in, R_out, d_min)
        cand_coords = spec.expand(u)
        ok, min_pair = _is_feasible(cand_coords, R_in, R_out, d_min)

        if ok:
            cand_eta = evaluate_eta(cand_coords, instance)
            if cand_eta < best_eta:
                best_eta = cand_eta
                best_coords = cand_coords
                best_spec = spec
                best_u = u.copy()
                print(
                    f"  [restart {idx + 1}/{restarts} ({spec.n8},{spec.n_ax},{spec.n_diag}) | {time.time() - t0:.1f}s] "
                    f"new best eta = {best_eta:.10f} (min_pair={min_pair:.6f})",
                    flush=True,
                )
        if (idx + 1) % 4 == 0 or (idx + 1) == restarts:
            print(f"  ... completed {idx + 1}/{restarts} restarts ({time.time() - t0:.1f}s)", flush=True)

    # Tight local polish on the winning D4 candidate
    if best_spec is not None and best_u is not None:
        bounds_p = _d4_bounds(best_spec, R_in, R_out)

        def polish_obj_and_grad(u_vec: np.ndarray) -> tuple[float, np.ndarray]:
            coords = best_spec.expand(u_vec)
            eta_val, grad_xy = eta_and_grad(coords, instance)
            pen_val, grad_pen = separation_penalty_and_grad(coords, d_min + 1e-7, 5e5)
            return eta_val + pen_val, best_spec.pullback_grad(u_vec, grad_xy + grad_pen)

        res_polish = minimize(
            polish_obj_and_grad,
            best_u,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds_p,
            options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-10},
        )
        u_polish = project_feasible_d4(res_polish.x, best_spec, R_in, R_out, d_min)
        polish_coords = best_spec.expand(u_polish)
        ok_p, min_pair_p = _is_feasible(polish_coords, R_in, R_out, d_min)
        if ok_p:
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
    parser = argparse.ArgumentParser(description="Run D4-symmetric multi-start L-BFGS-B challenger.")
    parser.add_argument("--instances", default=Path("instances.json"), type=Path)
    parser.add_argument("--restarts", default=8, type=int)
    parser.add_argument("--seed", default=20261214, type=int)
    parser.add_argument("--out", default=Path("challenger_submission.json"), type=Path)
    parser.add_argument("--tiers", nargs="*", default=None, help="Optional tier names (e.g. L1 L2 L3) to run.")
    parser.add_argument("--overwrite", action="store_true", help="Re-optimize selected instances even if already in --out.")
    args = parser.parse_args()

    inst_doc = json.loads(args.instances.read_text(encoding="utf-8"))
    solutions = {}
    if args.out.exists():
        existing = json.loads(args.out.read_text(encoding="utf-8")).get("solutions", {})
        valid_ids = {item["id"] for item in inst_doc["instances"]}
        solutions = {k: v for k, v in existing.items() if k in valid_ids}

    for inst in inst_doc["instances"]:
        if args.tiers is not None and inst.get("tier") not in args.tiers:
            continue
        if inst["id"] in solutions and not args.overwrite:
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
            "solver_name": "d4-wirtinger-adjoint-lbfgsb",
            "attribution": "Demetrio Belenky | Independent researcher | radiatus-generis | solver",
            "solutions": solutions,
        }
        args.out.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")

    print("=== Done ===", flush=True)


if __name__ == "__main__":
    main()
