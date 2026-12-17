# acoustic-bandgap-cloak-v1

Constructive broadband acoustic cloaking via finite discrete clusters of sound-hard cylinders in 2D Helmholtz multiple scattering.

## Open Question

Can an arrangement of $N$ identical rigid (Neumann / sound-hard) circular cylinders of radius $a$, confined within an annular cloak domain $R_{\mathrm{in}} \le \|\mathbf{x}_i\|_2 \le R_{\mathrm{out}}$ and separated by $\|\mathbf{x}_i - \mathbf{x}_j\|_2 \ge d_{\min}$ ($i \neq j$), scatter substantially less total acoustic energy than the bare core cylinder of radius $R_0 = 1.0$ across a discrete broadband wavenumber grid $k \in [k_{\min}, k_{\max}]$ and multiple incident angles $\theta_{\mathrm{inc}} \in \Theta$?

Specifically, minimize the averaged normalized total scattering cross-section
$$\eta(\mathbf{x}_1, \dots, \mathbf{x}_N) = \frac{1}{|K||\Theta|} \sum_{k \in K} \sum_{\theta_{\mathrm{inc}} \in \Theta} \frac{\sigma_{\mathrm{scat}}(k, \theta_{\mathrm{inc}}; \mathbf{x}_1, \dots, \mathbf{x}_N)}{\sigma_{\mathrm{bare}}(k)}$$
subject to the geometric feasibility constraints
$$R_{\mathrm{in}} \le \|\mathbf{x}_i\|_2 \le R_{\mathrm{out}} \quad (1 \le i \le N), \qquad \|\mathbf{x}_i - \mathbf{x}_j\|_2 \ge d_{\min} \quad (1 \le i < j \le N),$$
and strictly beat the published converged `challenger_submission.json` records ($\eta < \eta_{\mathrm{record}}$) while ensuring omnidirectional leakage $\eta_{\mathrm{omni}}$ beats both the bare core ($1.0$) and the concentric-ring baselines on L2 and L3.

- **Positive result**: Constructive coordinate sets $\mathbf{x}_1, \dots, \mathbf{x}_N$ satisfying all geometric constraints (within `tol_geom = 1e-12`), multipole truncation convergence (`rel_diff(M, M+2) <= 1e-5`), omnidirectional leakage $\eta_{\mathrm{omni}} < \min(1.0, \eta_{\mathrm{concentric}})$ on L2/L3, and strictly beating the published converged `challenger_submission.json` records ($\eta < \eta_{\mathrm{record}}$) on all tiers.
- **Negative / open bound**: Establishing rigorous finite-$N$ lower bounds on $\eta$ for finite $(N, a, R_{\mathrm{in}}, R_{\mathrm{out}}, d_{\min}, K, \Theta)$ or proving impossibility below a given threshold.

## Mathematical Specification

### Governing Equation & Boundary Conditions

In $\mathbb{R}^2 \setminus \bigcup_{j=0}^{N} \overline{B(\mathbf{x}_j, r_j)}$, where cylinder $j = 0$ is the core at $\mathbf{x}_0 = (0, 0)$ with radius $r_0 = R_0 = 1.0$ and cylinders $j = 1, \dots, N$ are the cloak scatterers at $\mathbf{x}_j$ with radius $r_j = a$, the total acoustic pressure field $u(\mathbf{x}) = u^{\mathrm{inc}}(\mathbf{x}) + u^{\mathrm{scat}}(\mathbf{x})$ satisfies the 2D scalar Helmholtz equation:
$$(\nabla^2 + k^2) u(\mathbf{x}) = 0$$
under time-harmonic $e^{-i\omega t}$ convention, with sound-hard (Neumann) boundary conditions on every cylinder boundary:
$$\left.\frac{\partial u}{\partial n}\right|_{\partial B(\mathbf{x}_j, r_j)} = 0, \qquad j = 0, 1, \dots, N.$$
The incident plane wave at angle $\theta_{\mathrm{inc}}$ is $u^{\mathrm{inc}}(\mathbf{x}) = \exp\bigl(i k (x \cos\theta_{\mathrm{inc}} + y \sin\theta_{\mathrm{inc}})\bigr)$.

### Foldy–Lax / Graf-Addition-Theorem Formulation

Expanding the scattered field in outgoing cylindrical multipoles truncated at order $M$:
$$u^{\mathrm{scat}}(\mathbf{x}) = \sum_{j=0}^{N} \sum_{n=-M}^{M} c_{j,n} H_n^{(1)}(k|\mathbf{x}-\mathbf{x}_j|) e^{i n \arg(\mathbf{x}-\mathbf{x}_j)},$$
and applying Graf's addition theorem between centers $\mathbf{x}_j$ and $\mathbf{x}_\ell$ ($\ell \neq j$), the Neumann boundary condition yields the coupled linear system $A\mathbf{c} = \mathbf{b}$ of dimension $(N+1)(2M+1)$:
$$c_{j,n} - T_{j,n} \sum_{\ell \neq j} \sum_{m=-M}^{M} H_{m-n}^{(1)}(k|\mathbf{x}_j - \mathbf{x}_\ell|) e^{i(m-n)\arg(\mathbf{x}_j - \mathbf{x}_\ell)} c_{\ell,m} = T_{j,n} e^{i k \mathbf{x}_j \cdot \hat{\mathbf{d}}_{\mathrm{inc}}} i^n e^{-i n \theta_{\mathrm{inc}}},$$
where $T_{j,n} = -J_n'(k r_j) / H_n^{(1)\prime}(k r_j)$ is the isolated-cylinder Neumann Mie T-matrix diagonal and $\hat{\mathbf{d}}_{\mathrm{inc}} = (\cos\theta_{\mathrm{inc}}, \sin\theta_{\mathrm{inc}})$. To maintain conditioning at high multipole orders, the solver and verifier use the symmetrically scaled system $\tilde{A}\tilde{\mathbf{c}} = \tilde{\mathbf{b}}$ with $s_{j,n} = \max(\sqrt{|T_{j,n}|}, 10^{-300})$ and $\mathbf{c} = \mathbf{s} \odot \tilde{\mathbf{c}}$.

### Scattering Cross-Section & Normalized Objective

The far-field scattering amplitude is
$$S(\theta) = \sum_{j=0}^{N} e^{-i k (x_j \cos\theta + y_j \sin\theta)} \sum_{n=-M}^{M} c_{j,n} (-i)^n e^{i n \theta},$$
giving the total scattering cross-section via periodic trapezoidal quadrature:
$$\sigma_{\mathrm{scat}}(k, \theta_{\mathrm{inc}}) = \frac{2}{\pi k} \int_0^{2\pi} |S(\theta)|^2\, d\theta.$$
The bare-core reference cross-section is $\sigma_{\mathrm{bare}}(k) = \frac{4}{k} \sum_{n=-M}^{M} |T_{0,n}|^2$, and the normalized scattering leakage is $\eta(k, \theta_{\mathrm{inc}}) = \sigma_{\mathrm{scat}}(k, \theta_{\mathrm{inc}}) / \sigma_{\mathrm{bare}}(k)$.

## Benchmark Instances & Record Thresholds

| Tier | Instance ID | $N$ | $R_0$ | $[R_{\mathrm{in}}, R_{\mathrm{out}}]$ | $a$ | $d_{\min}$ | Wavenumbers $k$ | Incident Angles $\theta_{\mathrm{inc}}$ (rad) | $M$ | Concentric Baseline $\eta$ | Record $\eta_{\mathrm{record}}$ |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| L1 | `easy_n18_mono_k16` | 18 | 1.0 | $[1.35, 2.60]$ | 0.14 | 0.32 | `[1.6]` | `[0.0]` | 11 | 1.1076792294 | **0.3224048173** |
| L2 | `medium_n28_wideangle_k18` | 28 | 1.0 | $[1.35, 2.85]$ | 0.13 | 0.30 | `[1.8]` | `[0.0, pi/8, pi/4]` | 11 | 1.2816105526 | **0.8771983914** |
| L3 | `hard_n36_broadband_k18_22` | 36 | 1.0 | $[1.35, 3.10]$ | 0.12 | 0.28 | `[1.8, 1.9, 2.0, 2.1, 2.2]` | `[0.0, pi/12, pi/6, pi/4]` | 11 | 1.2659866525 | **0.9512834524** |

Record thresholds are set to the published converged `challenger_submission.json` values (24.86%–70.89% leakage reduction below the concentric-ring reference baselines) so trivial rescalings (e.g., `0.9999 * baseline`) or minor perturbations cannot beat the record.

## Verified Results Summary

| Instance | Concentric Baseline $\eta$ | Challenger $\eta$ | Leakage Reduction (%) | $d_{\min}$ | Record $\eta_{\mathrm{record}}$ | Status |
| --- | ---: | ---: | ---: | ---: | ---: | :--- |
| `easy_n18_mono_k16` | 1.107679 | 0.322405 | 70.89% | 0.320000 | 0.3224048173 | PASS (published record) |
| `medium_n28_wideangle_k18` | 1.281606 | 0.877198 | 31.55% | 0.300000 | 0.8771983914 | PASS (published record) |
| `hard_n36_broadband_k18_22` | 1.265987 | 0.951283 | 24.86% | 0.280000 | 0.9512834524 | PASS (published record) |

## Literature Context

This benchmark poses a finite-cluster discrete-scatterer broadband minimization problem that is distinct from prior cloaking paradigms:
- **Continuum transformation acoustics** (Pendry, Schurig & Smith, *Science* 312, 1780–1782, 2006; Cummer & Schurig, *New J. Phys.* 9, 45, 2007) relies on continuous anisotropic mass-density/bulk-modulus tensors rather than discrete identical rigid scatterers.
- **Scattering cancellation / mantle cloaking** (Alù & Engheta, *Phys. Rev. E* 72, 016623, 2005) uses homogeneous plasmonic or metasurface shells to cancel dominant low-order multipoles, typically at subwavelength or narrowband regimes.
- **Topology-optimized optical and acoustic cloaks**: Andkjær & Sigmund (*Appl. Phys. Lett.* 98, 021112, 2011; `doi:10.1063/1.3540687`) introduced gradient-based topology optimization for an **optical** (dielectric) cloak, and subsequently extended the approach to an **airborne acoustic** cloak (*J. Vib. Acoust.* 135(4), 041011, 2013; `doi:10.1115/1.4023828`); see also García-Chocano et al. (*Appl. Phys. Lett.* 99, 074102, 2011) for discrete sonic-crystal ground-plane cloaks.
- **Discrete-scatterer multipole acoustic cloaking**: Amirkulova & Norris (*J. Theor. Comput. Acoust.* 28(04), 1950016, 2020; `doi:10.1142/S2591728519500166`) and Tran, Amirkulova & Khatami (*J. Theor. Comput. Acoust.* 30(03), 2240005, 2022; `doi:10.1142/S2591728522400059`) developed analytical-gradient and optimization methods for discrete cylindrical scatterer clusters in 2D Helmholtz multiple scattering.

No prior exact closed-form global optima are known for these discrete, constrained, multi-wavenumber and multi-angle rigid-cylinder cluster instances.

## Deterministic Reproducibility & Workflow

Run all commands under single-threaded BLAS for deterministic execution:

```bash
# 1. Run unit tests (optical theorem, reciprocity, preconditioning, adjoint FD, verifier)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m unittest discover -s tests -v

# 2. Deterministically regenerate concentric-ring baselines
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/build_baselines.py

# 3. Verify baselines and challenger submissions independently
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check --submission baselines_submission.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check --submission challenger_submission.json
# For new submissions attempting to beat the published records:
# OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check --submission <your_submission.json> --require-record

# 4. Fast smoke test of challenger CLI (use --restarts 2 on a small instance; full sweep uses --restarts 16 --seed 20261214)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/run_challenger.py --restarts 2 --seed 20261214 --out /tmp/challenger_smoke.json

# 5. Summarize baseline vs challenger table
python3 scripts/summarize_results.py

# 6. Verify file integrity
sha256sum -c SHA256SUMS
```

## Licensing & Tools

- **Code** (`src/`, `scripts/`, `tests/`): [Apache-2.0](file:///home/demetriobelenky/acoustic-bandgap-cloak/LICENSE)
- **Benchmark specification & documentation** (`README.md`, `instances.json`, `schema/`, `trajectory/`): [CC BY 4.0](file:///home/demetriobelenky/acoustic-bandgap-cloak/LICENSE-DOCS)
- Tools used: Gemini 4 Hydrogen (Medium) via Google Antigravity CLI (agy) and Python.

### Contributors

Demetrio Belenky | Independent researcher | radiatus-generis | proposer, checker-author, solver
