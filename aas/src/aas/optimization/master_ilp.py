"""Master 0-1 ILP Selection Solver using HiGHS via scipy.optimize.milp."""
from __future__ import annotations
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from typing import Any, Sequence
from aas.model import ASPProblem, SolutionStatus
from aas.epistemic.separation import generate_efd_cuts_for_obligation


class MasterCandidate:
    def __init__(
        self,
        selected_operations: frozenset[str],
        transitive_prerequisites: frozenset[str],
        witness_assignments: dict[str, frozenset[str]],
        non_witness_operations: frozenset[str],
        cost: float,
        tokens: int,
        risk: float,
    ):
        self.selected_operations = selected_operations
        self.transitive_prerequisites = transitive_prerequisites
        self.witness_assignments = witness_assignments
        self.non_witness_operations = non_witness_operations
        self.cost = cost
        self.tokens = tokens
        self.risk = risk


class MasterSolveResult:
    def __init__(
        self,
        status: SolutionStatus,
        candidate: MasterCandidate | None = None,
        solver_runtime_ms: float = 0.0,
        explanation: str = "",
    ):
        self.status = status
        self.candidate = candidate
        self.solver_runtime_ms = solver_runtime_ms
        self.explanation = explanation


class MasterILPSolver:
    """Solves the Master Witness Selection Problem via 0-1 ILP."""

    def __init__(self, problem: ASPProblem):
        self.problem = problem
        self.problem.validate_well_formedness()

        self.op_list = sorted(list(problem.operations.keys()))
        self.obl_list = sorted(list(problem.obligations.keys()))
        self.num_ops = len(self.op_list)
        self.num_obls = len(self.obl_list)

        self.op_to_idx = {op_id: i for i, op_id in enumerate(self.op_list)}
        self.obl_to_idx = {obl_id: j for j, obl_id in enumerate(self.obl_list)}

        # Variable index layout:
        # [0, num_ops): x_a (selection)
        # [num_ops, num_ops + num_ops * num_obls): y_{a, omega} (assignment)
        self.num_vars = self.num_ops + (self.num_ops * self.num_obls)

    def _y_idx(self, op_idx: int, obl_idx: int) -> int:
        return self.num_ops + (op_idx * self.num_obls) + obl_idx

    def solve(
        self,
        assignment_cuts: Sequence[frozenset[tuple[str, str]]] = (),
        structural_cuts: Sequence[frozenset[str]] = (),
        time_limit_sec: float | None = None,
    ) -> MasterSolveResult:
        """Formulate and solve Master ILP with optional Benders cuts."""
        import time

        # Check for unmodeled consequential operations
        for op in self.problem.operations.values():
            if op.is_consequential:
                return MasterSolveResult(
                    status=SolutionStatus.UNSUPPORTED,
                    explanation=(
                        f"Operation {op.id} is consequential (rho >= tau_Pi) and requires recursive "
                        f"sub-admission accounting not yet modeled in Phase 1."
                    ),
                )

        # A completed local fault basis gives kappa_E <= m for m-of-q.
        for obl in self.problem.obligations.values():
            if obl.efd_threshold > obl.quorum_cardinality:
                return MasterSolveResult(
                    status=SolutionStatus.INFEASIBLE_PROVEN,
                    explanation=f"Obligation {obl.id} requires kappa_E above its quorum cardinality.",
                )

        start_t = time.perf_counter()

        # 1. Objective: min sum_a c(a) x_a
        c = np.zeros(self.num_vars)
        for i, op_id in enumerate(self.op_list):
            c[i] = self.problem.operations[op_id].cost

        # 2. Binary bounds: all in [0, 1]
        lb = np.zeros(self.num_vars)
        ub = np.ones(self.num_vars)

        # Eligibility: force y_{a, omega} = 0 if not eligible
        for i, op_id in enumerate(self.op_list):
            for j, obl_id in enumerate(self.obl_list):
                if not self.problem.check_eligibility(op_id, obl_id):
                    y_var = self._y_idx(i, j)
                    ub[y_var] = 0.0

        bounds = Bounds(lb=lb, ub=ub)
        integrality = np.ones(self.num_vars)

        # 3. Build constraints
        rows: list[np.ndarray] = []
        lhs: list[float] = []
        rhs: list[float] = []

        # Constraint 1: Linking y_{a, omega} <= x_a ==> y_{a, omega} - x_a <= 0
        for i in range(self.num_ops):
            for j in range(self.num_obls):
                row = np.zeros(self.num_vars)
                row[self._y_idx(i, j)] = 1.0
                row[i] = -1.0
                rows.append(row)
                lhs.append(-np.inf)
                rhs.append(0.0)

        # Constraint 2: Operational prerequisite closure x_a <= x_u ==> x_a - x_u <= 0
        for i, op_id in enumerate(self.op_list):
            op = self.problem.operations[op_id]
            for pre_id in op.prerequisites:
                u_idx = self.op_to_idx[pre_id]
                row = np.zeros(self.num_vars)
                row[i] = 1.0
                row[u_idx] = -1.0
                rows.append(row)
                lhs.append(-np.inf)
                rhs.append(0.0)

        # Constraint 3: Quorum coverage: sum_a y_{a, omega} >= k_omega
        for j, obl_id in enumerate(self.obl_list):
            obl = self.problem.obligations[obl_id]
            row = np.zeros(self.num_vars)
            for i in range(self.num_ops):
                row[self._y_idx(i, j)] = 1.0
            rows.append(row)
            lhs.append(float(obl.quorum_cardinality))
            rhs.append(np.inf)

        # Constraint 4: Epistemic diversity cuts
        # For each C subseteq F with |C| < kappa_E^min:
        # sum_{a: X(a) cap C != emptyset} y_{a, omega} <= m_omega - 1
        for j, obl_id in enumerate(self.obl_list):
            obl = self.problem.obligations[obl_id]
            if obl.efd_threshold > 1:
                candidate_cuts = generate_efd_cuts_for_obligation(
                    frozenset(self.problem.fault_domains.union(
                        *(self.problem.get_exposure_set(op_id) for op_id in self.op_list)
                    )),
                    obl.efd_threshold,
                )
                for cut in candidate_cuts:
                    row = np.zeros(self.num_vars)
                    for i, op_id in enumerate(self.op_list):
                        exp = self.problem.get_exposure_set(op_id)
                        if exp.intersection(cut):
                            row[self._y_idx(i, j)] = 1.0
                    rows.append(row)
                    lhs.append(-np.inf)
                    rhs.append(float(obl.quorum_cardinality - 1))

        # Constraint 5: Resource budgets
        # Cost budget
        b = self.problem.budgets
        if b.cost_budget < float("inf"):
            row = np.zeros(self.num_vars)
            for i, op_id in enumerate(self.op_list):
                row[i] = self.problem.operations[op_id].cost
            rows.append(row)
            lhs.append(-np.inf)
            rhs.append(b.cost_budget)

        # Token budget
        if b.token_budget < 10**12:
            row = np.zeros(self.num_vars)
            for i, op_id in enumerate(self.op_list):
                row[i] = self.problem.operations[op_id].tokens
            rows.append(row)
            lhs.append(-np.inf)
            rhs.append(float(b.token_budget))

        # Risk budget
        if b.risk_budget < float("inf"):
            row = np.zeros(self.num_vars)
            for i, op_id in enumerate(self.op_list):
                row[i] = self.problem.operations[op_id].risk
            rows.append(row)
            lhs.append(-np.inf)
            rhs.append(b.risk_budget)

        # Constraint 6: Assignment Benders cuts
        for cut in assignment_cuts:
            row = np.zeros(self.num_vars)
            for op_id, obl_id in cut:
                if op_id in self.op_to_idx and obl_id in self.obl_to_idx:
                    i = self.op_to_idx[op_id]
                    j = self.obl_to_idx[obl_id]
                    row[self._y_idx(i, j)] = 1.0
            rows.append(row)
            lhs.append(-np.inf)
            rhs.append(float(len(cut) - 1))

        # Constraint 7: Precedence Structural cuts
        for s_cut in structural_cuts:
            row = np.zeros(self.num_vars)
            for op_id in s_cut:
                if op_id in self.op_to_idx:
                    row[self.op_to_idx[op_id]] = 1.0
            rows.append(row)
            lhs.append(-np.inf)
            rhs.append(float(len(s_cut) - 1))

        A = np.array(rows)
        constraints = LinearConstraint(A, lhs, rhs)

        options: dict[str, Any] = {}
        if time_limit_sec is not None:
            options["time_limit"] = time_limit_sec

        res = milp(
            c=c,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options=options,
        )

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        if res.status == 2:
            return MasterSolveResult(
                status=SolutionStatus.INFEASIBLE_PROVEN,
                solver_runtime_ms=elapsed_ms,
                explanation="HiGHS proven infeasibility for Master ILP.",
            )
        elif res.status == 1:
            # Time limit
            if res.x is not None:
                status = SolutionStatus.FEASIBLE_NOT_PROVEN_OPTIMAL
            else:
                return MasterSolveResult(
                    status=SolutionStatus.TIMEOUT_NO_INCUMBENT,
                    solver_runtime_ms=elapsed_ms,
                    explanation="Solver timed out without finding an integer incumbent.",
                )
        elif res.status == 0:
            status = SolutionStatus.OPTIMAL
        else:
            return MasterSolveResult(
                status=SolutionStatus.INTERNAL_ERROR,
                solver_runtime_ms=elapsed_ms,
                explanation=f"HiGHS solver returned unexpected status code {res.status}: {res.message}",
            )

        # Parse solution vector
        x_sol = res.x[:self.num_ops]
        selected_ops = set()
        for i, op_id in enumerate(self.op_list):
            if x_sol[i] > 0.5:
                selected_ops.add(op_id)

        witness_assignments: dict[str, set[str]] = {obl_id: set() for obl_id in self.obl_list}
        manifest_ops: set[str] = set()
        for i, op_id in enumerate(self.op_list):
            for j, obl_id in enumerate(self.obl_list):
                y_val = res.x[self._y_idx(i, j)]
                if y_val > 0.5:
                    witness_assignments[obl_id].add(op_id)
                    manifest_ops.add(op_id)

        # Compute transitive closure from selected ops
        closure = self.problem.get_prerequisite_closure(selected_ops)
        all_selected = selected_ops.union(closure)

        frozen_assignments = {obl: frozenset(w) for obl, w in witness_assignments.items()}
        non_witness = all_selected - manifest_ops
        transitive_pre = all_selected - manifest_ops

        tot_cost = sum(self.problem.operations[op].cost for op in all_selected)
        tot_tok = sum(self.problem.operations[op].tokens for op in all_selected)
        tot_risk = sum(self.problem.operations[op].risk for op in all_selected)

        candidate = MasterCandidate(
            selected_operations=frozenset(all_selected),
            transitive_prerequisites=frozenset(transitive_pre),
            witness_assignments=frozen_assignments,
            non_witness_operations=frozenset(non_witness),
            cost=tot_cost,
            tokens=tot_tok,
            risk=tot_risk,
        )

        return MasterSolveResult(
            status=status,
            candidate=candidate,
            solver_runtime_ms=elapsed_ms,
            explanation="Master ILP candidate successfully solved.",
        )
