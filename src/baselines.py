"""
Deterministic concentric-ring and zigzag-annulus reference baseline generator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.scattering import evaluate_eta


def generate_concentric_baseline(instance: dict) -> np.ndarray:
    """
    Place N cylinders across concentric rings inside [R_in + margin, R_out - margin]
    with guaranteed pairwise separation >= d_min.
    """
    N = int(instance["N"])
    R_in = float(instance["R_in"])
    R_out = float(instance["R_out"])
    d_min = float(instance["d_min"])

    # Try 2 or 3 concentric rings and pick the best verified eta
    best_coords = None
    best_eta = float("inf")

    for n_rings in (2, 3):
        if n_rings == 2:
            radii_rings = [R_in + 0.25 * (R_out - R_in), R_in + 0.75 * (R_out - R_in)]
            c0 = 4 * (N // 8)
            counts = [c0, N - c0]
        else:
            radii_rings = [
                R_in + 0.16 * (R_out - R_in),
                R_in + 0.50 * (R_out - R_in),
                R_in + 0.84 * (R_out - R_in),
            ]
            c0 = 4 * max(1, N // 12)
            c1 = 4 * max(1, (N - c0) // 8)
            counts = [c0, c1, N - c0 - c1]

        if any(c <= 0 or c % 4 != 0 for c in counts):
            continue

        # Check radial spacing and intra-ring chord spacing
        if any(radii_rings[m + 1] - radii_rings[m] < d_min + 1e-6 for m in range(n_rings - 1)):
            continue
        feasible_rings = True
        for r_ring, cnt in zip(radii_rings, counts):
            chord = 2.0 * r_ring * np.sin(np.pi / max(2, cnt))
            if chord < d_min + 1e-6:
                feasible_rings = False
                break
        if not feasible_rings:
            continue

        pts = []
        for idx, (r_ring, cnt) in enumerate(zip(radii_rings, counts)):
            offset = (np.pi / cnt) if (idx % 2 == 1) else 0.0
            thetas = offset + np.linspace(0.0, 2.0 * np.pi, cnt, endpoint=False)
            pts.append(np.column_stack([r_ring * np.cos(thetas), r_ring * np.sin(thetas)]))
        coords = np.vstack(pts)

        eta_val = evaluate_eta(coords, instance)
        if eta_val < best_eta:
            best_eta = eta_val
            best_coords = coords

    if best_coords is None:
        raise RuntimeError(f"Could not construct valid concentric baseline for {instance['id']}")
    return best_coords


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate concentric baselines.")
    parser.add_argument("--instances", default=Path("instances.json"), type=Path)
    parser.add_argument("--out", default=Path("baselines_submission.json"), type=Path)
    args = parser.parse_args()

    inst_doc = json.loads(args.instances.read_text(encoding="utf-8"))
    solutions = {}

    for inst in inst_doc["instances"]:
        coords = generate_concentric_baseline(inst)
        eta_val = evaluate_eta(coords, inst)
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
        print(f"[{inst['id']}] concentric baseline eta = {eta_val:.10f} (min_pair={min_pair:.6f})")

    out_doc = {
        "benchmark_id": inst_doc["benchmark_id"],
        "solver_name": "concentric-ring-baseline",
        "attribution": "Demetrio Belenky | Independent researcher | radiatus-generis | solver",
        "solutions": solutions,
    }
    args.out.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
