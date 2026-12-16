# Redacted Run Trajectory — `acoustic-bandgap-cloak-v1`

Append-only reproducibility log for `acoustic-bandgap-cloak-v1`.

## 1. Environment & Deterministic Settings

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

- **Optimizer**: `scripts/run_challenger.py --restarts 32 --seed 20261214` (polar-coordinate Wirtinger-adjoint L-BFGS-B with 2-stage smooth cubic-hinge separation penalty continuation and alternating feasibility projection polish)
- **Baseline generator**: `scripts/build_baselines.py` (deterministic 2- and 3-ring concentric baseline)
- **Verifier**: `python3 -m src.check --submission <file>` (independent Graf-addition-theorem multipole evaluation at $M$ and $M+2$, strict annular and pairwise separation checks, and target threshold checks)

## 2. 32-Restart Challenger Progression (`challenger.log`)

Full 32-restart run (`--restarts 32 --seed 20261214`) producing `challenger_submission.json`:

| Instance | Event / Restart | Elapsed (s) | Best $\eta$ | $\min_{i<j}\|\mathbf{x}_i-\mathbf{x}_j\|_2$ |
| :--- | :--- | ---: | ---: | ---: |
| `easy_n18_mono_k16` | `[init]` baseline | 0.0 | 1.1076792294 | 0.921585 |
| `easy_n18_mono_k16` | `[restart 1/32]` | 42.2 | 0.4445285764 | 0.320000 |
| `easy_n18_mono_k16` | `[restart 2/32]` | 94.1 | 0.3236961536 | 0.320000 |
| `easy_n18_mono_k16` | `[restart 19/32]` | 1141.1 | **0.3194266704** | 0.320000 |
| `easy_n18_mono_k16` | `[complete 32/32]` | 1934.9 | 0.3194266704 | 0.320000 |
| `medium_n28_wideangle_k18` | `[init]` baseline | 0.0 | 1.2816105526 | 0.767697 |
| `medium_n28_wideangle_k18` | `[restart 1/32]` | 209.2 | 0.4554838155 | 0.300000 |
| `medium_n28_wideangle_k18` | `[restart 4/32]` | 831.2 | 0.4546345488 | 0.300000 |
| `medium_n28_wideangle_k18` | `[restart 17/32]` | 3640.9 | **0.4537000089** | 0.300000 |
| `medium_n28_wideangle_k18` | `[complete 32/32]` | 12158.5 | 0.4537000089 | 0.300000 |
| `hard_n36_broadband_k18_22` | `[init]` baseline | 0.0 | 1.2659866525 | 0.620792 |
| `hard_n36_broadband_k18_22` | `[restart 1/32]` | 1506.5 | 0.5900171610 | 0.280000 |
| `hard_n36_broadband_k18_22` | `[restart 3/32]` | 5057.9 | 0.5733086598 | 0.280000 |
| `hard_n36_broadband_k18_22` | `[restart 9/32]` | 13820.7 | 0.5649096545 | 0.280000 |
| `hard_n36_broadband_k18_22` | `[restart 18/32]` | 28789.5 | 0.5636987684 | 0.280000 |
| `hard_n36_broadband_k18_22` | `[restart 24/32]` | 51576.5 | 0.5432115747 | 0.280000 |
| `hard_n36_broadband_k18_22` | `[restart 31/32]` | 75125.0 | 0.5397009841 | 0.280000 |
| `hard_n36_broadband_k18_22` | `[restart 32/32]` | 78795.8 | **0.5247924963** | 0.280000 |
| `hard_n36_broadband_k18_22` | `[complete 32/32]` | 78795.8 | 0.5247924963 | 0.280000 |

## 3. Unit Test Output

Command:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m unittest discover -s tests -v
```
Output:
```text
test_adjoint_gradient_vs_fd_and_verifier_rejections (test_physics.TestPhysics.test_adjoint_gradient_vs_fd_and_verifier_rejections)
Analytical Wirtinger-adjoint gradient matches central FD (<1e-7) and verifier rejects violations. ... ok
test_preconditioning_equivalence_and_high_order_stability (test_physics.TestPhysics.test_preconditioning_equivalence_and_high_order_stability)
Unscaled vs symmetrically scaled systems agree at M=11; scaled remains stable at M=17. ... ok
test_reciprocity_and_concentric_rotational_invariance (test_physics.TestPhysics.test_reciprocity_and_concentric_rotational_invariance)
Reciprocity under incident-angle reversal and rotational invariance of concentric rings. ... ok
test_single_cylinder_optical_theorem_and_energy_conservation (test_physics.TestPhysics.test_single_cylinder_optical_theorem_and_energy_conservation)
Single sound-hard cylinder satisfies optical theorem sigma = -(4/k) Re(S(theta_inc)). ... ok

----------------------------------------------------------------------
Ran 4 tests in 1.912s

OK
```

## 4. Deterministic Baseline Regeneration & Bit-Exact Check

Command:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/build_baselines.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/build_baselines.py --out /tmp/baselines_check.json
cmp -s baselines_submission.json /tmp/baselines_check.json && echo "BIT-EXACT MATCH"
```
Output:
```text
[easy_n18_mono_k16] concentric baseline eta = 1.1076792294 (min_pair=0.921585)
[medium_n28_wideangle_k18] concentric baseline eta = 1.2816105526 (min_pair=0.767697)
[hard_n36_broadband_k18_22] concentric baseline eta = 1.2659866525 (min_pair=0.620792)
BIT-EXACT MATCH
```

## 5. Independent Verifier (`src.check`) Outputs

### Baselines (`baselines_submission.json`)
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check --submission baselines_submission.json
```
```text
[easy_n18_mono_k16] PASS | eta=1.1076792294 | d_min=0.921585 | conv=1.20e-08 | target=False
[medium_n28_wideangle_k18] PASS | eta=1.2816105526 | d_min=0.767697 | conv=1.09e-07 | target=False
[hard_n36_broadband_k18_22] PASS | eta=1.2659866525 | d_min=0.620792 | conv=7.00e-09 | target=False
```

### Challenger (`challenger_submission.json`)
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check --submission challenger_submission.json --require-target
```
```text
[easy_n18_mono_k16] PASS | eta=0.3194266140 | d_min=0.320000 | conv=6.48e-06 | target=True
[medium_n28_wideangle_k18] PASS | eta=0.4537001026 | d_min=0.300000 | conv=3.43e-06 | target=True
[hard_n36_broadband_k18_22] PASS | eta=0.5247925085 | d_min=0.280000 | conv=5.47e-06 | target=True
```

## 6. Results Summary (`scripts/summarize_results.py`)

```text
| Instance | Concentric Baseline eta | Challenger eta | Leakage Reduction (%) | d_min |
| --- | ---: | ---: | ---: | ---: |
| easy_n18_mono_k16 | 1.107679 | 0.319427 | 71.16% | 0.320000 |
| medium_n28_wideangle_k18 | 1.281611 | 0.453700 | 64.60% | 0.300000 |
| hard_n36_broadband_k18_22 | 1.265987 | 0.524792 | 58.55% | 0.280000 |
```
