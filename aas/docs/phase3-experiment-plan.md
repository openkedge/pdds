# AAS Phase 3 Experiment Plan: Evaluation, Ablations, and Reproducibility

## 1. Executive Summary & Objective

This document defines the rigorous experimental methodology, benchmark configurations, baselines, ablations, and statistical analysis for **Phase 3** of **Assurance-Aware Semantic Scheduling (AAS)** in Post-Deterministic Distributed Systems (PDDS).

The objective is to establish defensible, empirical evidence answering six central research questions (RQs) regarding the effectiveness, overhead, and safety of assurance scheduling under risk, freshness decay, and epistemic correlation.

---

## 2. Research Questions & Experimental Mapping

### RQ1 — Temporal Freshness Robustness
- **Question**: How much does completion-aware JIT scheduling improve successful admission under heterogeneous operation latencies and evidence lifetimes?
- **Independent Variables**: Evidence lifetime $\\Delta t_\\omega$ (1s to 60s), conservative latency $\\hat{\\ell}(a)$ (0.1s to 10s), post-observation latency $\\ell_{\\mathrm{post}}(a)$, clock skew $\\epsilon_{\\mathrm{skew}}$, concurrency limit $K_{\\max} \\in \\{1, 2, \\infty\\}$, right-tail latency multiplier.
- **Dependent Metrics**: Freshness-valid admission rate, stale failure count, receipt expiration count, dispatch latency, wasted expenditure on expired acquisitions.
- **Baselines**: B1 (Serial Forward), B3 (Static Parallel), B5 (Constraint-Aware Forward), B4 (Full AAS Backward-JIT).

### RQ2 — Epistemic Fault Domain (EFD) Diversity
- **Question**: What financial and latency overhead is required to satisfy stronger EFD diversity constraints ($\\kappa_E \\ge 1, 2, 3$)? How does fault-domain awareness prevent correlated failures under common-mode faults?
- **Independent Variables**: Required cut threshold $\\kappa_E^{\\min} \\in \\{1, 2, 3\\}$, number of available verifiers ($m \\in [4, 40]$), fault domain universe size ($p \\in [3, 24]$), common-mode concentration ratio, independent verifier cost premium.
- **Dependent Metrics**: Total financial cost, admission latency, correlated failure rate, number of selected operations, solver runtime, EFD cut generation count, safe refusal rate.
- **Baselines**: B2 (Greedy Cost Portfolio), B6 (Constraint-Aware Selection), B4 (Full AAS), B7 (Exact Joint Oracle).

### RQ3 — Joint Optimization vs Decomposed Separation
- **Question**: How close is the decomposed LBBD AAS optimizer to the exact minimum-cost solution? Does joint witness selection and temporal scheduling outperform decoupled selection followed by independent scheduling?
- **Independent Variables**: Problem size ($|\\Omega| \\in [1, 6]$, $|\\mathcal{A}| \\in [2, 16]$), precedence density, concurrency limit $K_{\\max}$, tightness of freshness lifespans.
- **Dependent Metrics**: Relative optimality gap vs Exact Oracle, feasibility agreement rate, false-infeasibility count, planning wall-clock time, cut iterations.
- **Baselines**: B6 (Decoupled Selection then Scheduling), B4 (Full AAS LBBD), B7 (Exact Joint Oracle).

### RQ4 — Adaptive Replanning Efficacy & Receipt Reuse
- **Question**: How much work, cost, and latency does incremental repair save compared with full resynthesis? Under which conditions does receipt reuse help or hurt?
- **Independent Variables**: Risk-escalation frequency ($p_{\\mathrm{escalate}} \\in [0.0, 0.5]$), state-version invalidation probability, number of newly emitted obligations ($|\\Delta \\Omega^+| \\in [1, 3]$), replanning deadline slack.
- **Dependent Metrics**: Valid admission rate, online repair latency (ms), reused receipt count, discarded receipt count, repeated operation count, incremental cost, total cost.
- **Baselines**: B4 (Full AAS Incremental Repair), B8 (Full Resynthesis on Event), Static Plan without Repair.

### RQ5 — Consequential Diagnostic Overhead & Remediation Liveness
- **Question**: What is the overhead of consequential diagnostic admission? How do risk-stratification depth, diagnostic branching, and recursive resource consumption affect feasibility and deadlock freedom?
- **Independent Variables**: Diagnostic recursion depth ($d \\in [1, 4]$), branching factor ($b \\in [1, 3]$), diagnostic execution cost and latency, risk-stratification partial order compliance vs violation (negative control).
- **Dependent Metrics**: Admission overhead, recursive operation count, cumulative cost, cumulative latency, deadlock detection count, budget exhaustion rate, safe refusal rate.
- **Baselines**: Non-consequential baseline, Full AAS Stratified ADG, Unstratified cyclic control (deadlock demonstration).

### RQ6 — System Scalability & Controller Overhead
- **Question**: How do optimizer time, temporal feasibility checks, conflict generation, and repair overhead scale with problem size ($|\\Omega|, |\\mathcal{A}|$) and fault-domain complexity ($|\\mathbb{F}|$)?
- **Independent Variables**: Obligation count ($|\\Omega| \\in [2, 24]$), Operation catalogue size ($|\\mathcal{A}| \\in [5, 100]$), Fault domain universe ($|\\mathbb{F}| \\in [5, 50]$).
- **Dependent Metrics**: Master 0-1 ILP solve time (ms), Backward JIT check time (\\(\\mu\\)s), Authoritative STN solve time (ms), LBBD iteration count, memory consumption.
- **Baselines**: Full AAS LBBD vs Progress-Based Greedy Fallback vs Exact Oracle.

---

## 3. Comparative Baselines (B1 – B8)

| ID | Name | Description | Key Characteristic |
| :--- | :--- | :--- | :--- |
| **B1** | Serial Forward (ASAP) | Schedules operations sequentially in catalog order, starting immediately. | Prone to evidence staleness when long operations execute after short-lived ones. |
| **B2** | Greedy Cost Portfolio | Selects the cheapest verifiers covering required claims without EFD awareness. | Prone to correlated failure when cheap verifiers share failure domains. |
| **B3** | Static Parallel | Dispatches all candidate operations concurrently at $t=0$; no JIT alignment or replanning. | Wastes early validity on short-lived evidence. |
| **B4** | **Full AAS (Proposed)** | Joint 0-1 ILP selection, EFD diversity cuts, Backward-JIT / Authoritative temporal alignment, and closed-loop adaptive repair. | Complete mathematical assurance framework. |
| **B5** | Constraint-Aware Forward | Enforces quorums, EFD, and budgets, but uses forward earliest-start execution instead of backward-JIT. | Isolates the specific contribution of JIT alignment. |
| **B6** | Decoupled Selection + Sched | Solves Master ILP first, then runs temporal scheduling without conflict-cut feedback loops. | Isolates the contribution of LBBD joint decomposition. |
| **B7** | **Exact Joint Oracle** | Exhaustive search over portfolios, serializations, and STN difference logic. | Ground truth optimality reference for small bounded instances. |
| **B8** | Full Resynthesis | Upon any runtime event or risk shift, throws away partial state and synthesizes an entirely new plan from scratch without receipt reuse. | Isolates the benefit of incremental repair and receipt reuse. |

---

## 4. Benchmark Scenarios

### Scenario A: PostgreSQL Failover
- Primary failover proposal following suspected network partition.
- Obligations: Cluster topology ($k=1, \\Delta t=30$s), Replication lag $\\le 100$ms ($k=2, \\kappa_E=2, \\Delta t=5$s), Primary fencing attestation ($k=1, \\Delta t=10$s, latency 4--8s), Rollback dry-run (consequential).
- Environmental Dynamics: Disk I/O degradation event triggering replication lag spike; secondary replica risk escalation from $\\rho_0$ to $\\rho_1$ adding secondary buffer check.

### Scenario B: Kubernetes Node Remediation
- Automated drain and cordoning of worker node.
- Obligations: Pod Disruption Budget ($k=1, \\Delta t=20$s), Persistent Volume detach ($k=1, \\Delta t=15$s), Ingress route update ($k=1, \\Delta t=10$s), Health witnesses ($k=2, \\kappa_E=2, \\Delta t=10$s).
- Environmental Dynamics: In-flight workload migration stalls, modifying cluster version vector $\\nu_s$.

### Scenario C: Cloud IAM / Security Boundary Change
- Cross-account VPC peering and security group update.
- Obligations: IAM role attestation ($k=1, \\Delta t=60$s), Network flow reachability simulation ($k=2, \\kappa_E=2, \\Delta t=30$s), Dual-control authorization ($k=1, \\Delta t=120$s).
- Environmental Dynamics: Telemetry proxy failure; upstream API rate-limit delay.

---

## 5. Dual Evaluation Modes & Outcome Accounting

### Mode A: Retrospective Scheduler Evaluation
The scheduler attempts candidate dispatches without gateway intervention. An independent evaluation oracle evaluates the attempted dispatch and classifies defects:
- Staleness violations.
- Epistemic correlation violations.
- Precedence / deadline violations.

### Mode B: Enforced CAC Gateway
Every policy must pass through an authoritative enforcing CAC Gateway. The gateway blocks any non-conforming certificate:
- **Valid Admission**: Dispatch authorized with certified valid receipts throughout $[t_{\\mathrm{dispatch}}, t_{\\mathrm{dispatch}} + \\delta_{\\mathrm{exec}}]$.
- **Safe Refusal**: Deterministic safe refusal when budgets/deadlines cannot be met, preventing unsafe action execution.
- **Rejected Attempt / Retried**: Inadmissible candidate blocked at boundary.

### Outcome Accounting Dimensions:
1. Quorum satisfied (True/False).
2. EFD diversity satisfied ($\\kappa_E \\ge \\kappa_E^{\\min}$) (True/False).
3. Freshness satisfied across execution window (True/False).
4. State version valid ($\\nu_s == \\nu_{\\mathrm{live}}$) (True/False).
5. Hard deadline met ($t_{\\mathrm{disp}} + \\delta_{\\mathrm{exec}} \\le T_{\\mathrm{dead}}$) (True/False).
6. Budget respected (Cost, Tokens, Risk) (True/False).
7. Gateway authorization granted (True/False).

### Mutually Exclusive Primary Classification Hierarchy:
1. **Correlated Failure**: Violates $\\kappa_E \\ge \\kappa_E^{\\min}$.
2. **Stale Failure**: Satisfies $\\kappa_E$ but contains expired receipts.
3. **Budget/Deadline Failure**: Exceeds wall-clock deadline or resource budget.
4. **Safe Refusal**: Scheduler halted execution safely without attempting invalid dispatch.
5. **Valid Dispatch**: All invariants strictly satisfied.

---

## 6. Execution Order & Reproducibility Protocol

1. **Deterministic Seeds**: All trials parameterized by reproducible seeds (1000 through 2199).
2. **Immutable Raw Data**: Traces exported to `experiments/results/raw/` in JSON/CSV format.
3. **Automated Analysis**: `experiments/analysis.py` derives summary metrics, confidence intervals, and tables from raw files.
