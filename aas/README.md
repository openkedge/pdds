# Assurance-Aware Semantic Scheduling (AAS)
## Experimental Evaluation, Ablation Studies, and Reproducibility (Phase 3)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Status: Phase 3 Complete](https://img.shields.io/badge/Phase%203-Reproducible-brightgreen.svg)]()

> **Executable prototype and experimental evaluation harness for:**
> *"Assurance-Aware Semantic Scheduling for Agentic Distributed Systems: Scheduling Evidence Acquisition Under Risk, Freshness, and Epistemic Dependencies."*

---

## 1. Overview & Architecture

**AAS** is the admission-time assurance scheduling subsystem in the Post-Deterministic Distributed Systems (PDDS) stack. Operating between Cognitive Admission Control (**CAC**) and Transactional Execution (**TCT**), AAS translates declarative assurance obligations into an optimal, prospectively admissible evidence acquisition plan $\pi^*$.

### Key Capabilities Across Phases 1–3
- **Phase 1 (Formal Core & Optimizer)**:
  - Strongly-typed Pydantic AST with domain invariants and cycle detection.
  - Epistemic Fault Domain (EFD) diversity cuts enforcing $\kappa_E(W) \ge \kappa_E^{\min}$.
  - Completion-Aware Freshness (Theorem 1) validating evidence validity through protected execution.
  - Logic-Based Benders Decomposition (LBBD) with HiGHS 0-1 Master ILP and temporal search. Small portfolios use exhaustive ordering fallback when the heuristic misses a schedule; an uncertified search failure returns `INDETERMINATE` and never generates a conflict cut.
  - Independent Exact Joint Oracle providing proven minimum-cost reference baselines.
- **Phase 2 (Adaptive Runtime & Gateways)**:
  - Deterministic virtual-clock discrete-event execution backend with lognormal network jitter ($\sigma=0.35$).
  - CAC Admission Gateway enforcing Mode A (retrospective candidate scoring) and Mode B (authoritative admission enforcement).
  - Multi-resource conservation ledger ($B_{\mathrm{rem}} + B_{\mathrm{resv}} + B_{\mathrm{commit}} = B_{\mathrm{total}}$).
  - Atomic Adaptive Plan Repair Transaction (Algorithm 2) with receipt reuse and generation tracking.
  - Consequential Diagnostic Admission Engine with strict risk stratification on the Assurance Dependency Graph (ADG).
- **Phase 3 (Empirical Evaluation & Reproducibility)**:
  - 1,200 proposal instances across three benchmark families (PostgreSQL Failover, Kubernetes Node Remediation, Cloud IAM Boundary).
  - 14,400 total trial executions comparing 8 policies (B1 Serial Forward, B2 Greedy Portfolio, B3 Static Parallel, B4 Full AAS, B5 Constraint-Aware Forward, B6 Separate Sched, B7 Exact Oracle, B8 Full Resynthesis).
  - Parametric sweeps for RQ1 (Freshness), RQ2 (EFD Diversity), RQ3 (Joint Optimality), RQ4 (Adaptive Replanning), RQ5 (Consequential Diagnostics), RQ6 (Scalability), and Section 14 (Systematic Ablations).
  - Automated generation of publication-ready figures (PNG & PDF) and manuscript tables (Markdown & LaTeX).

---

## 2. Directory Layout

```
aas/
├── README.md                      # Installation, testing, CLI and reproduction guide
├── pyproject.toml                 # Package definition and dependencies
├── docs/
│   ├── phase1-plan.md             # Formal Phase 1 implementation & mathematical spec
│   ├── phase3-experiment-plan.md  # Detailed Phase 3 evaluation plan
│   ├── phase3-results.md          # Complete empirical findings and statistical analysis
│   ├── phase3-reproducibility.md  # Detailed reproduction steps and seed matrix
│   └── manuscript-corrections.md  # Methodological corrections and Table 1 revisions
├── src/aas/
│   ├── model/                     # Typed models: Obligation, Operation, Problem, Plan, Validator
│   ├── epistemic/                 # EFD diversity, hitting-set calculator, ILP cuts
│   ├── temporal/                  # Theorem 1 freshness, Backward-JIT, Authoritative solver
│   ├── optimization/              # Master ILP (HiGHS), LBBD loop, Exact Oracle, Greedy fallback
│   ├── runtime/                   # Virtual clock, Ledger, CAC Gateway, Adaptive Executor, ADG
│   └── cli.py                     # Typer CLI interface (validate, solve, compare, experiment)
├── experiments/
│   ├── scenarios/                 # PostgreSQL, Kubernetes, and Cloud IAM generators
│   ├── baselines/                 # B1-B8 baseline implementations and unified policy runner
│   ├── accounting.py              # Multi-dimensional failure tracking and priority hierarchy
│   ├── runner.py                  # Batch orchestration with immutable CSV/JSON exports
│   ├── exp_main_comparative.py    # Section 8 & 9 Main Comparative Benchmark
│   ├── exp_freshness_sweep.py     # RQ1 Freshness lifetime sweep & K_max=1 test case
│   ├── exp_efd_sweep.py           # RQ2 Epistemic diversity sweep (kappa_E in {1, 2, 3})
│   ├── exp_optimality_scale.py    # RQ3 Optimality gap & RQ6 Solver scalability
│   ├── exp_adaptive_repair.py     # RQ4 Incremental repair vs full resynthesis
│   ├── exp_diagnostics.py         # RQ5 Consequential ADG risk stratification
│   ├── exp_ablations.py           # Section 14 Systematic single-factor ablations
│   ├── analysis.py                # Statistical analysis (bootstrap CIs, percentiles)
│   ├── export_figures.py          # High-DPI publication plots (PNG & PDF)
│   ├── export_tables.py           # Publication tables (LaTeX and Markdown)
│   └── results/                   # Immutable raw data, summaries, figures, and tables
│       ├── raw/                   # Raw CSV and JSON execution traces
│       ├── figures/               # Generated high-resolution plots
│       └── tables/                # Generated publication tables
├── tests/                         # Full Pytest test suite (50 tests passing)
│   ├── unit/                      # Unit tests (AST, EFD, freshness, master ILP, temporal, oracle, runtime)
│   ├── integration/               # 18 mandatory scenario tests from Section 10
│   ├── adversarial/               # Minimized counterexamples (K_max=1, correlated traps)
│   └── property/                  # Hypothesis property-based testing vs Exact Oracle
└── tables/                        # Exported LaTeX and Markdown tables for manuscript
```

---

## 3. Quickstart & Installation

Requirements: Python 3.10+ (tested on Python 3.13).

```bash
# Clone or enter directory
cd openkedge/pdds/aas

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install package in editable mode with development dependencies
pip install -e ".[dev]"
```

---

## 4. Running Regression Tests

Run all 50 formal core, runtime, and adversarial tests:
```bash
pytest tests/
```

---

## 5. Experiment Runner and CLI Commands

The CLI tool `aas` provides dedicated subcommands for executing benchmarks, regenerating figures, and reproducing tables:

```bash
# List all available experiments and research questions
aas experiment list

# Run a fast pilot across all 3 scenarios (30 instances, 180 trials)
aas experiment pilot --trials 30

# Run the full comparative benchmark (1,200 instances, 14,400 total trials)
aas experiment main --trials 1200

# Run individual research question sweeps
aas experiment freshness    # RQ1: Freshness sweep and K_max=1 adversarial test
aas experiment efd          # RQ2: Epistemic diversity sweep (kappa_E in {1, 2, 3})
aas experiment optimality   # RQ3 & RQ6: Optimality gap vs Exact Oracle & Scaling
aas experiment repair       # RQ4: Adaptive replanning vs full resynthesis
aas experiment diagnostics  # RQ5: Consequential ADG risk stratification
aas experiment ablations    # Section 14: Systematic ablation studies (A-G)

# Regenerate publication figures and tables from saved raw data
aas experiment figures      # Renders PNG and PDF plots to experiments/results/figures/
aas experiment tables       # Renders Markdown and LaTeX tables to tables/
```

---

## 6. Summary of Experimental Results (1,200 Instances)

### Mode A: Retrospective Candidate Scoring (7,200 Trials)
| Scheduler Policy | Valid Dispatch | Stale Failures | Correlated Failures | Safe Refusals | Mean Latency (s) | Total Cost ($) | Replan (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Serial Forward (ASAP) | 21.92% (263/1200) | 7.83% (94/1200) | 61.50% (738/1200) | 8.75% (105/1200) | 7.70 (p95: 7.70) | $0.1100 | --- |
| Greedy Cost Portfolio | 22.08% (265/1200) | 7.67% (92/1200) | 61.50% (738/1200) | 8.75% (105/1200) | 2.40 (p95: 2.40) | $0.1100 | --- |
| Static Parallel | 40.58% (487/1200) | 50.00% (600/1200) | 0.00% (0/1200) | 9.42% (113/1200) | 4.09 (p95: 6.50) | $0.1419 | --- |
| **AAS (Proposed)** | **71.92% (863/1200)** | **7.58% (91/1200)** | **0.00% (0/1200)** | **20.50% (246/1200)** | **4.55 (p95: 6.29)** | **$0.1521** | **5.01** |
| Constraint-Aware Forward | 40.58% (487/1200) | 50.00% (600/1200) | 0.00% (0/1200) | 9.42% (113/1200) | 4.09 (p95: 6.50) | $0.1419 | --- |
| Separate Sched (No Refinement) | 71.92% (863/1200) | 7.58% (91/1200) | 0.00% (0/1200) | 20.50% (246/1200) | 4.55 (p95: 6.29) | $0.1521 | --- |

### Mode B: Enforced CAC Gateway Boundary (7,200 Trials)
Under Mode B, every policy operates behind the mandatory CAC Admission Gateway. Any proposal containing expired or correlated evidence is blocked before physical dispatch:
- **Correlated Blocked**: 61.50% of Greedy Portfolio dispatches are blocked at the gateway.
- **Stale Refused**: 50.00% of Static Parallel dispatches are blocked due to telemetry expiration.
- **AAS Admitted**: 71.92% of proposals are admitted safely with verified Theorem 1 certificates; the remaining 20.50% are halted deterministically as safe refusals under unrecoverable network splits.
