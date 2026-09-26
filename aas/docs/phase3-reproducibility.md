# AAS Reproducibility Guide and Artifact Verification (Phase 3)

This document provides exact, end-to-end instructions for reproducing all experimental evaluation results, statistical summaries, publication figures, and manuscript tables for:

**"Assurance-Aware Semantic Scheduling for Agentic Distributed Systems: Scheduling Evidence Acquisition Under Risk, Freshness, and Epistemic Dependencies."**

---

## 1. Environment and Dependencies

The experimental framework runs on Python 3.10+ (tested on Python 3.13) with no external commercial solver licenses required. All linear and integer programs are solved using the open-source **HiGHS** 0-1 branch-and-cut engine via `scipy.optimize.milp`.

### Directory Layout
All source code and experiment results are maintained within the project root:
```
openkedge/pdds/aas/
├── src/aas/                    # Core formal model, optimizers, and runtime engine
│   ├── model/                  # Obligations, operations, problems, plans
│   ├── epistemic/              # EFD diversity cuts and minimum hitting sets
│   ├── temporal/               # Theorem 1, Backward JIT, and Authoritative Solver
│   ├── optimization/           # HiGHS Master ILP, Exact Oracle, LBBD Decomposition
│   └── runtime/                # Virtual clock, Ledger, CAC Gateway, Adaptive Engine
├── experiments/                # Reproducible experiment runner & benchmarks
│   ├── scenarios/              # PostgreSQL, Kubernetes, and Cloud IAM generators
│   ├── baselines/              # B1-B8 scheduling and adaptive policies
│   ├── accounting.py           # Independent dimension outcome accounting
│   ├── runner.py               # Batch runner with deterministic hashing
│   ├── exp_main_comparative.py # Main benchmark (Section 8 & 9)
│   ├── exp_freshness_sweep.py  # RQ1 Freshness sweep & K_max=1 test case
│   ├── exp_efd_sweep.py        # RQ2 Epistemic fault diversity sweep
│   ├── exp_optimality_scale.py # RQ3 Optimality gap & RQ6 Scalability
│   ├── exp_adaptive_repair.py  # RQ4 Incremental repair vs full resynthesis
│   ├── exp_diagnostics.py      # RQ5 Consequential ADG risk stratification
│   ├── exp_ablations.py        # Section 14 Systematic ablations (A-G)
│   ├── analysis.py             # Statistical analysis (bootstrap CIs, percentiles)
│   ├── export_figures.py       # High-DPI publication plots (PNG & PDF)
│   └── export_tables.py        # Publication tables (LaTeX and Markdown)
├── docs/                       # Technical reports & evaluation specifications
└── tests/                      # Pytest suite (unit, integration, property, adversarial)
```

---

## 2. Reproduction Commands (CLI)

The `aas` command line interface exposes dedicated subcommands for executing and reproducing each research question:

### A. List Available Experiments
```bash
aas experiment list
```

### B. Run a Fast Pilot (30 instances across all 3 scenarios)
```bash
aas experiment pilot --trials 30
```

### C. Run the Main Comparative Benchmark (1,200 instances)
```bash
aas experiment main --trials 1200
```
Runs both:
- **Mode A (Retrospective Scheduler Evaluation)**: Offline oracle candidate scoring.
- **Mode B (Enforced CAC Gateway Boundary)**: Online authoritative gateway enforcement.

### D. Run Individual Research Question Sweeps
```bash
# RQ1: Temporal Freshness Sweep and K_max=1 Adversarial Test
aas experiment freshness

# RQ2: Epistemic Fault Domain Diversity Sweep (kappa_E in {1, 2, 3})
aas experiment efd

# RQ3 & RQ6: Optimality Gap vs Exact Oracle and Problem Size Scalability
aas experiment optimality

# RQ4: Adaptive Replanning vs Full Resynthesis Benchmark
aas experiment repair

# RQ5: Consequential Diagnostic Admission & Risk Stratification
aas experiment diagnostics

# Section 14: Systematic Single-Factor Ablation Studies
aas experiment ablations
```

### E. Regenerate Publication Figures and Tables
All figures and tables can be deterministically re-rendered from the immutable raw CSV traces without re-running long simulations:
```bash
# Regenerate plots in experiments/results/figures/ and figures/
aas experiment figures

# Regenerate tables in experiments/results/tables/ and tables/
aas experiment tables
```

---

## 3. Deterministic Seed Matrix

To guarantee 100% bitwise reproducibility of simulated workloads, network latency draws, and fault injections, fixed seeds are partitioned across benchmark families:

| Scenario / Experiment | Seed Range | Deterministic Latency Distribution | Fault Injection Model |
| :--- | :--- | :--- | :--- |
| **PostgreSQL Failover** | `1000 .. 1399` | Lognormal($\mu = \ln \ell(a), \sigma = 0.35$) | $p=24$ domains, 15% rate, 1-3 FDs |
| **Kubernetes Node Drain** | `1400 .. 1799` | Lognormal($\mu = \ln \ell(a), \sigma = 0.35$) | $p=24$ domains, 15% rate, 1-3 FDs |
| **Cloud IAM Boundary** | `1800 .. 2199` | Lognormal($\mu = \ln \ell(a), \sigma = 0.35$) | $p=24$ domains, 15% rate, 1-3 FDs |
| **RQ1 Freshness Sweep** | `2000 .. 2999` | Deterministic scale $\times$ Lognormal | Isolated from fault refutations |
| **RQ2 EFD Sweep** | `3000 .. 3999` | Nominal latencies $\times$ Lognormal | Correlated domain fault injection |
| **RQ3 Exact Optimality** | `4000 .. 4499` | Exact oracle comparison | Bounded instances |
| **RQ4 Adaptive Repair** | `5000 .. 5499` | Mid-flight timeout injection | State bumps (`v1` -> `v2`) |
| **Section 14 Ablations** | `6000 .. 6499` | Paired identical workload | Single mechanism toggles |

---

## 4. Immutable Artifact Registry

All trial executions emit immutable, raw structured records before any aggregation:

### Raw Results Directory (`experiments/results/raw/`)
1. `main_comparative_1200inst_mode_a_retrospective.csv` & `.json`: 7,200 trials in Mode A.
2. `main_comparative_1200inst_mode_b_enforced_gateway.csv` & `.json`: 7,200 trials in Mode B.
3. `rq1_freshness_sweep.csv` & `.json`: Freshness sweep and $K_{\max}=1$ adversarial runs.
4. `rq2_efd_sweep.csv` & `.json`: $\kappa_E$ diversity sweeps.
5. `rq3_optimality_gap.csv`: Certified gaps vs independent exact oracle.
6. `rq4_adaptive_repair.csv`: Reused receipts, discarded receipts, and repair times.
7. `rq5_diagnostics.csv`: ADG depth, cycles, and risk stratification metrics.
8. `rq6_scalability.csv`: Solving time percentiles vs $|\Omega|$ and $|\mathcal{A}|$.
9. `ablations.csv` & `.json`: Ablation studies A-G.

### Publication Figures (`experiments/results/figures/` and `figures/`)
- `fig1_freshness_vs_latency.png` & `.pdf`: Admission rate & latency vs freshness lifetime.
- `fig2_efd_cost_frontier.png` & `.pdf`: Financial cost and correlated failures vs $\kappa_E$.
- `fig3_repair_vs_resynthesis.png` & `.pdf`: Repair time and cost savings from receipt reuse.
- `fig4_optimality_gap.png` & `.pdf`: Empirical distribution of optimality gaps.
- `fig5_solver_scaling.png` & `.pdf`: Master ILP wallclock scaling up to 48 operations.
- `fig6_ablation_waterfall.png` & `.pdf`: Contribution of each individual AAS component.

### Publication Tables (`experiments/results/tables/` and `tables/`)
- `tab1_main_comparison.tex` & `.md`: Main comparison table across all policies.
- `tab3_ablations.tex` & `.md`: Comprehensive single-factor ablation table.
