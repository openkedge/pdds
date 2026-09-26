# AAS Phase 1 Implementation Plan: Formal Core, Optimizer, and Independent Exact Oracle

## 1. Executive Summary & Objective

This document lays out the architectural, mathematical, and implementation specification for **Phase 1** of **Assurance-Aware Semantic Scheduling (AAS)** in Post-Deterministic Distributed Systems (PDDS).

The objective of Phase 1 is to build an executable, mathematically sound optimizer that translates Cognitive Admission Control (CAC) assurance obligations $\Omega$ into a prospectively feasible, minimum-cost evidence acquisition plan $\pi^*$, validated against an independent exact oracle.

Key constraints enforced:
1. **Witness Quorum Requirements**: Each obligation $\omega$ receives at least $k_\omega$ eligible witnesses.
2. **Epistemic Fault Domain (EFD) Diversity**: For each obligation $\omega$, the assigned witness set $W_\omega$ satisfies $\kappa_E(W_\omega) \ge \kappa_E^{\min}(\omega)$, using the minimum hitting set formulation. Unknown exposure metadata conservatively defaults to universal exposure $\mathbb{F}$.
3. **Transitive Prerequisite Closure & Single Charging**: Every selected operation includes its transitive prerequisites, charged exactly once for cost, tokens, risk, and concurrency.
4. **Completion-Aware Freshness (Theorem 1)**: All assigned witnesses must remain valid across the entire protected execution window $[t_{\mathrm{dispatch}}, t_{\mathrm{dispatch}} + \delta_{\mathrm{exec}}]$ under clock skew $\epsilon_{\mathrm{skew}}$ and lead times $\delta_{\mathrm{ready}} = \delta_{\mathrm{verify}} + \delta_{\mathrm{mint}} + \delta_{\mathrm{disp}}$.
5. **Precedence, Concurrency ($K_{\max}$), and Deadlines**: Full temporal scheduling supporting sequentialization when concurrency is constrained.
6. **Sound Logic-Based Benders Decomposition (LBBD)**: Master ILP generates candidate witness portfolios; temporal subproblem checks temporal feasibility. Only sound conflict cuts are posted (assignment no-good cuts or precedence-chain structural cuts).
7. **Independent Exact Oracle**: Completely separate exhaustive search over bounded ASP problem instances for dual-system validation.

---

## 2. Mathematical Formalism & Invariants

### 2.1 Problem Tuple $\mathcal{P} = \langle \Omega, \mathcal{A}, B, \mathcal{D}, \mathcal{T}
angle$
- **Obligations $\Omega$**: $\{\omega = \langle \phi_\omega, \mathcal{E}_\omega, \Delta t_\omega, \kappa_E^{\min}(\omega), \mathcal{Q}_\omega
angle\}$ where $\mathcal{Q}_\omega = \langle k_\omega, \mathrm{pol}_\omega
angle$.
- **Operations $\mathcal{A}$**: $\{a = \langle c(a), \ell(a), \hat{\ell}(a), \operatorname{tok}(a), \operatorname{Cov}(a), \Delta t(a), \operatorname{Pre}(a), \mathcal{X}(a),
ho(a)
angle\}$.
- **Budgets $B$**: $\langle B_{\$}, B_{\mathrm{lat}}, B_{\mathrm{tok}}, B_{\mathrm{risk}}, K_{\max}
angle$.
- **Dependencies $\mathcal{D}$**: $\langle D_{\mathrm{op}}, D_{\mathrm{epi}}
angle$.
- **Temporal $\mathcal{T}$**: $\langle t_0, T_{\mathrm{dead}}, \delta_{\mathrm{exec}}, \delta_{\mathrm{disp}}, \delta_{\mathrm{verify}}, \delta_{\mathrm{mint}}, \epsilon_{\mathrm{skew}}
angle$.

### 2.2 Epistemic Diversity Cut $\kappa_E(W)$
Given candidate witnesses $W \subseteq \mathcal{A}$:
$$\kappa_E(W) = \min \left\{ |C| : C \subseteq \mathbb{F} \land
orall a \in W, \mathcal{X}(a) \cap C
eq \emptyset
ight\}$$
Conservative Default: If $\mathcal{X}(a)$ is unspecified or empty, $\mathcal{X}(a) = \mathbb{F}$.

### 2.3 Completion-Aware Dispatch Freshness (Theorem 1)
For required operations $V_{\mathrm{req}} = V_{\mathrm{manifest}} \cup \operatorname{Anc}_{D_{\mathrm{op}}}(V_{\mathrm{manifest}})$ and witness manifest $W_{\mathrm{all}}$:
$$\max_{a \in V_{\mathrm{req}}} C_\pi(a) + \delta_{\mathrm{ready}} + \delta_{\mathrm{exec}} + \epsilon_{\mathrm{skew}} \le \min_{e \in W_{\mathrm{all}}} \left( t_{\mathrm{obs}}(e) + \Delta t_{\mathrm{eff}}(e)
ight)$$
where $\delta_{\mathrm{ready}} = \delta_{\mathrm{verify}} + \delta_{\mathrm{mint}} + \delta_{\mathrm{disp}}$ and $\Delta t_{\mathrm{eff}}(a, \omega) = \min(\Delta t_\omega, \Delta t(a))$.

### 2.4 Master 0-1 ILP Formulation
$$\min_{\mathbf{x}, \mathbf{y}} \sum_{a \in \mathcal{A}} c(a) x_a$$
Subject to:
1. Selection linking: $y_{a, \omega} \le x_a \quad
orall a, \omega$
2. Prerequisite closure linking: $x_u \ge x_a \quad
orall a \in \mathcal{A}, u \in \operatorname{Pre}(a)$
3. Eligibility: $y_{a, \omega} = 0 \quad$ if $
eg \operatorname{Eligible}(a, \omega)$
4. Quorum coverage: $\sum_a y_{a, \omega} \ge k_\omega \quad
orall \omega$
5. EFD diversity cuts: $\sum_{a: \mathcal{X}(a) \cap C = \emptyset} y_{a, \omega} \ge 1 \quad
orall \omega,
orall C \subset \mathbb{F} 	ext{ with } |C| < \kappa_E^{\min}(\omega)$
6. Budgets: Financial ($\le B_{\$}$), Token ($\le B_{\mathrm{tok}}$), Risk ($\le B_{\mathrm{risk}}$)
7. Assignment Benders cuts: $\sum_{(a, \omega) \in A_{\mathrm{conflict}}} y_{a, \omega} \le |A_{\mathrm{conflict}}| - 1$
8. Precedence structural cuts: $\sum_{a \in V_{\mathrm{chain}}} x_a \le |V_{\mathrm{chain}}| - 1$

---

## 3. Architecture & Module Breakdown

```
src/aas/
├── model/                 # Typed immutable data structures & AST
│   ├── obligation.py      # Obligation, QuorumRule, EvidenceClass
│   ├── operation.py       # AssuranceOperation, Coverage, Risk
│   ├── problem.py         # Problem tuple, Budgets, TemporalConstraints, Dependencies
│   └── plan.py            # Plan DAG, SolutionStatus, ExecutionSchedule
├── epistemic/             # EFD evaluation & cut separation
│   ├── fault_domains.py   # Fault domain universe & exposure sets
│   ├── diversity.py       # Minimum hitting set kappa_E calculation & validator
│   └── separation.py      # EFD cut generator for ILP
├── temporal/              # Temporal reasoning & scheduling
│   ├── freshness.py       # Completion-aware freshness evaluator (Theorem 1)
│   ├── backward_jit.py    # Algorithm 1: Fast backward-JIT scheduler
│   └── exact_solver.py    # Authoritative discrete/continuous temporal feasibility solver
├── optimization/          # Mathematical optimization & decomposition
│   ├── master_ilp.py      # Master 0-1 ILP with HiGHS
│   ├── decomposition.py   # Logic-Based Benders Decomposition (LBBD) loop
│   ├── conflict.py        # Sound conflict isolation & cut synthesis
│   └── greedy.py          # Progress-based marginal score greedy fallback
├── runtime/
│   └── interfaces.py      # Abstract interfaces for Phase 2 (Dispatcher, CAC, Replanner)
└── cli.py                 # Command line interface & JSON serializer
```

---

## 4. Execution Milestones (M1 – M6)

- **M1: Core Modeling & Pure Validators**: Implement typed models, validation of cycles and inputs, EFD diversity calculator ($\kappa_E$), Theorem 1 freshness validator (prospective and realized modes).
- **M2: Independent Exact Oracle & Adversarial Fixtures**: Build the independent brute-force/exhaustive oracle over small bounded ASPs; develop the first 8 adversarial test fixtures.
- **M3: Master Optimizer & Prerequisite Accounting**: Implement the 0-1 ILP master solver using HiGHS via `scipy.optimize.milp`, enforcing single-charging of shared prerequisites and multi-obligation coverage.
- **M4: Dual-Path Temporal Schedulers**: Implement Fast Backward-JIT (Algorithm 1) and Authoritative Temporal Feasibility Solver (handling $K_{\max}=1$ sequentialization).
- **M5: Sound Decomposition & Greedy Fallback**: Wire the LBBD loop, sound conflict analysis, and progress-based greedy fallback.
- **M6: CLI, Full Test Suite (18+ scenarios), Examples, & Docs**: Implement CLI, PostgreSQL failover & epistemic correlation examples, run comprehensive test suite and oracle comparisons.
