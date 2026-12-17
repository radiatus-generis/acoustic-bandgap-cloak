"""
Deterministic Physics Commons verifier for acoustic-bandgap-cloak-v1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.scattering import evaluate_eta
from src.symmetry import check_d4_symmetry


def check_instance(coords_list: list, reported_eta: float, instance: dict, tolerances: dict) -> dict:
    tol_geom = float(tolerances["tol_geom"])
    tol_d4 = float(tolerances.get("tol_d4_symmetry", 1e-9))
    conv_tol = float(tolerances["multipole_convergence_rel_tol"])
    rep_tol = float(tolerances["reported_eta_rel_tol"])

    N = int(instance["N"])
    R_in = float(instance["R_in"])
    R_out = float(instance["R_out"])
    d_min = float(instance["d_min"])
    M = int(instance["multipole_order_M"])

    coords = np.asarray(coords_list, dtype=np.float64)
    if coords.shape != (N, 2) or not np.all(np.isfinite(coords)):
        raise ValueError(f"Expected finite coordinates of shape ({N}, 2), got {coords.shape}")

    radii = np.linalg.norm(coords, axis=1)
    min_r = float(np.min(radii))
    max_r = float(np.max(radii))
    if min_r < R_in - tol_geom:
        raise ValueError(f"Inner radius violation: min_r={min_r:.15f} < R_in={R_in}")
    if max_r > R_out + tol_geom:
        raise ValueError(f"Outer radius violation: max_r={max_r:.15f} > R_out={R_out}")

    diff = coords[:, None, :] - coords[None, :, :]
    pdist = np.linalg.norm(diff, axis=-1)
    iu = np.triu_indices(N, k=1)
    min_pair = float(np.min(pdist[iu]))
    if min_pair < d_min - tol_geom:
        raise ValueError(f"Pairwise separation violation: min_pair={min_pair:.15f} < d_min={d_min}")

    d4_max_err = check_d4_symmetry(coords, tol=tol_d4)

    eta_M = evaluate_eta(coords, instance, M_override=M)
    eta_M2 = evaluate_eta(coords, instance, M_override=M + 2)
    conv_rel_diff = abs(eta_M2 - eta_M) / max(1e-15, abs(eta_M2))
    if conv_rel_diff > conv_tol:
        raise ValueError(
            f"Multipole truncation M={M} unconverged: rel_diff={conv_rel_diff:.3e} > {conv_tol:.3e}"
        )

    rep_eta = float(reported_eta)
    if not np.isfinite(rep_eta) or rep_eta < 0.0:
        raise ValueError(f"Reported eta must be finite and non-negative, got {reported_eta}")

    rep_rel_diff = abs(rep_eta - eta_M) / max(1e-15, abs(eta_M))
    if rep_rel_diff > rep_tol:
        raise ValueError(
            f"Reported eta={rep_eta:.15f} disagrees with verified eta={eta_M:.15f} (rel={rep_rel_diff:.3e})"
        )

    omni_inst = dict(instance)
    omni_inst["incident_angles_rad"] = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False).tolist()
    eta_16 = evaluate_eta(coords, omni_inst, M_override=M)

    pi2_inst = dict(instance)
    pi2_inst["incident_angles_rad"] = [0.5 * np.pi]
    eta_pi2 = evaluate_eta(coords, pi2_inst, M_override=M)

    record_eta = instance.get("record_eta", instance.get("target_eta", instance.get("eta_target")))
    beats_record = None if record_eta is None else bool(eta_M < float(record_eta))

    return {
        "valid": True,
        "verified_eta": eta_M,
        "eta_M_plus_2": eta_M2,
        "eta_omni": eta_16,
        "eta_16": eta_16,
        "eta_pi2": eta_pi2,
        "d4_max_err": d4_max_err,
        "multipole_rel_diff": conv_rel_diff,
        "min_radius": min_r,
        "max_radius": max_r,
        "min_pair_dist": min_pair,
        "beats_record": beats_record,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify acoustic-bandgap-cloak-v1 submission.")
    parser.add_argument("--submission", required=True, type=Path)
    parser.add_argument("--instances", default=Path("instances.json"), type=Path)
    parser.add_argument(
        "--require-record",
        action="store_true",
        help="Fail if any instance does not strictly beat record_eta (and eta_omni < 1.0 on multi-angle tiers).",
    )
    args = parser.parse_args()

    inst_doc = json.loads(args.instances.read_text(encoding="utf-8"))
    sub_doc = json.loads(args.submission.read_text(encoding="utf-8"))

    if sub_doc.get("benchmark_id") != inst_doc["benchmark_id"]:
        print(f"ERROR: benchmark_id mismatch: {sub_doc.get('benchmark_id')}", file=sys.stderr)
        return 1

    tolerances = inst_doc["tolerances"]
    inst_map = {item["id"]: item for item in inst_doc["instances"]}
    solutions = sub_doc.get("solutions", {})

    all_ok = True
    for inst_id, inst in inst_map.items():
        if inst_id not in solutions:
            print(f"[{inst_id}] MISSING")
            all_ok = False
            continue
        sol = solutions[inst_id]
        try:
            res = check_instance(sol["coordinates"], sol["reported_eta"], inst, tolerances)
            print(
                f"[{inst_id}] PASS | eta={res['verified_eta']:.10f} | "
                f"eta_16={res['eta_16']:.10f} | eta(pi/2)={res['eta_pi2']:.10f} | "
                f"d4_err={res['d4_max_err']:.2e} | d_min={res['min_pair_dist']:.6f} | "
                f"conv={res['multipole_rel_diff']:.2e} | beats_record={res['beats_record']}"
            )
            if args.require_record:
                if res["beats_record"] is not True:
                    print(
                        f"[{inst_id}] FAIL | verified eta={res['verified_eta']:.10f} >= "
                        f"record_eta={inst.get('record_eta')}",
                        file=sys.stderr,
                    )
                    all_ok = False
                if len(inst["incident_angles_rad"]) > 1:
                    base_eta = inst.get("baseline_concentric_eta")
                    if res["eta_16"] >= 1.0 or (base_eta is not None and res["eta_16"] >= float(base_eta)):
                        print(
                            f"[{inst_id}] FAIL | eta_16={res['eta_16']:.10f} must beat 1.0 and baseline={base_eta}",
                            file=sys.stderr,
                        )
                        all_ok = False
        except Exception as exc:
            print(f"[{inst_id}] FAIL | {exc}", file=sys.stderr)
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
