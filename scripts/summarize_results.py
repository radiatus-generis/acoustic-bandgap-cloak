"""
Summarize concentric baseline vs challenger cloak results as a Markdown table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _min_pairwise_distance(coords_list: list) -> float:
    coords = np.asarray(coords_list, dtype=np.float64)
    n = coords.shape[0]
    if n < 2:
        return float("nan")
    diff = coords[:, None, :] - coords[None, :, :]
    pdist = np.linalg.norm(diff, axis=-1)
    return float(np.min(pdist[np.triu_indices(n, k=1)]))


def summarize_results(
    instances_path: Path,
    baselines_path: Path,
    challenger_path: Path,
) -> str:
    inst_doc = json.loads(instances_path.read_text(encoding="utf-8"))
    base_doc = json.loads(baselines_path.read_text(encoding="utf-8")) if baselines_path.exists() else {}
    chal_doc = json.loads(challenger_path.read_text(encoding="utf-8")) if challenger_path.exists() else {}

    base_solutions = base_doc.get("solutions", {})
    chal_solutions = chal_doc.get("solutions", {})

    lines = [
        "| Instance | Concentric Baseline eta | Challenger eta | Leakage Reduction (%) | d_min |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for inst in inst_doc.get("instances", []):
        inst_id = inst["id"]
        if inst_id not in base_solutions or inst_id not in chal_solutions:
            continue

        base_sol = base_solutions[inst_id]
        chal_sol = chal_solutions[inst_id]
        if "reported_eta" not in base_sol or "reported_eta" not in chal_sol:
            continue
        if "coordinates" not in chal_sol:
            continue

        base_eta = float(base_sol["reported_eta"])
        chal_eta = float(chal_sol["reported_eta"])
        reduction_pct = 100.0 * (base_eta - chal_eta) / base_eta if base_eta > 0.0 else float("nan")
        d_min = _min_pairwise_distance(chal_sol["coordinates"])

        lines.append(
            f"| {inst_id} | {base_eta:.6f} | {chal_eta:.6f} | {reduction_pct:.2f}% | {d_min:.6f} |"
        )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize acoustic-bandgap-cloak-v1 results.")
    parser.add_argument("--instances", default=Path("instances.json"), type=Path)
    parser.add_argument("--baselines", default=Path("baselines_submission.json"), type=Path)
    parser.add_argument("--challenger", default=Path("challenger_submission.json"), type=Path)
    args = parser.parse_args()

    print(summarize_results(args.instances, args.baselines, args.challenger))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
