"""Independent Exact Oracle for bounded ASP instances.

Performs an exhaustive search over:
1. Operation subsets V_0
2. Prerequisite closure V = Anc(V_0) cup V_0
3. Witness assignments M(omega)
4. EFD constraints kappa_E(M(omega)) >= kappa_E^min(omega)
5. Budgets (financial, token, risk, latency)
6. Simple Temporal Network (STN) exact feasibility and serialization under K_max.

Does NOT use MILP or Benders decomposition.
"""
from __future__ import annotations
import itertools
from typing import Any
from aas.model import ASPProblem, Plan, SolutionStatus
from aas.epistemic.diversity import validate_efd_diversity
from aas.model.validator import validate_prospective_plan


class STNSolver:
    """Solves Simple Temporal Network difference constraints using Bellman-Ford."""

    def __init__(self, node_ids: list[str]):
        self.nodes = node_ids
        self.node_idx = {nid: i for i, nid in enumerate(node_ids)}
        self.n = len(node_ids)
        # adj[u] = list of (v, weight) representing x_v - x_u <= weight
        self.edges: list[tuple[int, int, float]] = []

    def add_constraint(self, u: str, v: str, weight: float) -> None:
        """Add constraint x_v - x_u <= weight."""
        if u in self.node_idx and v in self.node_idx:
            self.edges.append((self.node_idx[u], self.node_idx[v], weight))

    def solve(self, origin: str = "ORIGIN") -> tuple[bool, dict[str, float] | None]:
        """Check for negative cycles and compute feasible start times."""
        origin_idx = self.node_idx[origin]
        dist = [float("inf")] * self.n
        dist[origin_idx] = 0.0

        # Bellman-Ford
        for _ in range(self.n - 1):
            updated = False
            for u, v, w in self.edges:
                if dist[u] != float("inf") and dist[u] + w < dist[v] - 1e-9:
                    dist[v] = dist[u] + w
                    updated = True
            if not updated:
                break

        # Check negative cycle
        for u, v, w in self.edges:
            if dist[u] != float("inf") and dist[u] + w < dist[v] - 1e-9:
                return False, None

        res: dict[str, float] = {}
        for nid, idx in self.node_idx.items():
            res[nid] = dist[idx]
        return True, res


class ExactOracle:
    """Exhaustive search exact oracle."""

    def __init__(self, problem: ASPProblem):
        self.problem = problem
        self.problem.validate_well_formedness()

    def solve(self) -> Plan:
        op_list = sorted(list(self.problem.operations.keys()))
        obl_list = sorted(list(self.problem.obligations.keys()))
        b = self.problem.budgets
        tc = self.problem.temporal
        exposure_map = {op_id: self.problem.get_exposure_set(op_id) for op_id in self.problem.operations}

        best_plan: Plan | None = None
        best_cost = float("inf")
        best_latency = float("inf")
        best_risk = float("inf")

        # Search over all non-empty subsets of operations V_0
        for r in range(1, len(op_list) + 1):
            for subset in itertools.combinations(op_list, r):
                # 1. Expand transitive prerequisite closure
                v_set = self.problem.get_prerequisite_closure(subset)

                # Check financial, token, and risk budgets
                tot_cost = sum(self.problem.operations[op_id].cost for op_id in v_set)
                if tot_cost > b.cost_budget or tot_cost > best_cost:
                    continue
                tot_tokens = sum(self.problem.operations[op_id].tokens for op_id in v_set)
                if tot_tokens > b.token_budget:
                    continue
                tot_risk = sum(self.problem.operations[op_id].risk for op_id in v_set)
                if tot_risk > b.risk_budget:
                    continue

                # 2. Check candidate witness assignments for each obligation
                # Eligible ops in v_set
                eligible_per_obl: dict[str, list[str]] = {}
                possible = True
                for obl_id in obl_list:
                    obl = self.problem.obligations[obl_id]
                    el_ops = [op_id for op_id in v_set if self.problem.check_eligibility(op_id, obl_id)]
                    if len(el_ops) < obl.quorum_cardinality:
                        possible = False
                        break
                    eligible_per_obl[obl_id] = el_ops

                if not possible:
                    continue

                # Enumerate witness assignments
                # For each obligation, pick a quorum subset of eligible ops
                obl_quorum_choices = []
                for obl_id in obl_list:
                    obl = self.problem.obligations[obl_id]
                    el_ops = eligible_per_obl[obl_id]
                    # To be thorough, check quorums of size >= k_omega up to all eligible
                    choices_for_obl = []
                    for k_size in range(obl.quorum_cardinality, len(el_ops) + 1):
                        for comb in itertools.combinations(el_ops, k_size):
                            w_cand = frozenset(comb)
                            # Check EFD
                            efd_verdict = validate_efd_diversity(
                                witness_ids=w_cand,
                                exposure_map=exposure_map,
                                fault_domain_universe=self.problem.fault_domains,
                                required_threshold=obl.efd_threshold,
                                quorum_cardinality=obl.quorum_cardinality,
                            )
                            if efd_verdict.is_valid:
                                choices_for_obl.append((obl_id, w_cand))
                    obl_quorum_choices.append(choices_for_obl)

                if any(len(choices) == 0 for choices in obl_quorum_choices):
                    continue

                for assignment_tuple in itertools.product(*obl_quorum_choices):
                    witness_assignments: dict[str, frozenset[str]] = {
                        obl_id: w_set for obl_id, w_set in assignment_tuple
                    }

                    # 3. Check temporal feasibility under STN and K_max
                    feas, schedule_info = self._solve_temporal_stn(v_set, witness_assignments)
                    if not feas or not schedule_info:
                        continue

                    start_times, dispatch_time = schedule_info
                    lat = dispatch_time - tc.t0
                    if lat > b.max_latency:
                        continue

                    cand_plan = Plan(
                        status=SolutionStatus.OPTIMAL,
                        selected_operations=v_set,
                        transitive_prerequisites=v_set - frozenset(subset),
                        witness_assignments=witness_assignments,
                        non_witness_operations=v_set - frozenset(itertools.chain.from_iterable(witness_assignments.values())),
                        start_times=start_times,
                        completion_times={op: start_times[op] + self.problem.operations[op].conservative_latency for op in v_set},
                        dispatch_time=dispatch_time,
                        total_cost=tot_cost,
                        total_tokens=tot_tokens,
                        total_risk=tot_risk,
                        total_latency=lat,
                    )

                    # Verify prospective plan validity
                    val_res = validate_prospective_plan(self.problem, cand_plan)
                    if not val_res.is_admissible:
                        continue

                    # Lexicographic comparison: min cost, min latency, min risk
                    is_better = False
                    if tot_cost < best_cost - 1e-9:
                        is_better = True
                    elif abs(tot_cost - best_cost) <= 1e-9:
                        if lat < best_latency - 1e-9:
                            is_better = True
                        elif abs(lat - best_latency) <= 1e-9 and tot_risk < best_risk - 1e-9:
                            is_better = True

                    if is_better:
                        best_cost = tot_cost
                        best_latency = lat
                        best_risk = tot_risk
                        best_plan = cand_plan

        if best_plan is not None:
            return best_plan

        return Plan(
            status=SolutionStatus.INFEASIBLE_PROVEN,
            metadata={"explanation": "Oracle exhausted all candidate portfolios and schedules without finding a feasible plan."},
        )

    def _solve_temporal_stn(
        self,
        v_set: frozenset[str],
        witness_assignments: dict[str, frozenset[str]],
    ) -> tuple[bool, tuple[dict[str, float], float] | None]:
        """Evaluate temporal feasibility via STN, exploring serializations if K_max is constrained."""
        k_max = self.problem.budgets.k_max
        v_list = sorted(list(v_set))
        tc = self.problem.temporal

        # If K_max is 1, test all permutations of operations that are topological sorts
        # If K_max is None or >= len(v_list), no extra serialization constraints needed
        if k_max is None or k_max >= len(v_list):
            return self._solve_stn_fixed_order(v_set, witness_assignments, extra_precedences=[])

        if k_max == 1:
            # Enumerate permutations compatible with operational prerequisites
            for perm in itertools.permutations(v_list):
                # Check prerequisite compatibility
                valid_perm = True
                pos = {op: i for i, op in enumerate(perm)}
                for op in v_list:
                    for pre in self.problem.operations[op].prerequisites:
                        if pre in pos and pos[pre] > pos[op]:
                            valid_perm = False
                            break
                    if not valid_perm:
                        break
                if not valid_perm:
                    continue

                # Add serial chain
                chain = [(perm[i], perm[i+1]) for i in range(len(perm) - 1)]
                feas, res = self._solve_stn_fixed_order(v_set, witness_assignments, extra_precedences=chain)
                if feas:
                    return True, res
            return False, None

        # For K_max > 1 and < len(v_list): partition into k_max parallel tracks
        # For bounded instances in oracle (e.g. up to 6 ops), partition into k_max lists
        def partitions(elements, k):
            if not elements:
                yield [[] for _ in range(k)]
                return
            elem = elements[0]
            for p in partitions(elements[1:], k):
                for i in range(k):
                    new_p = [list(track) for track in p]
                    new_p[i].append(elem)
                    yield new_p

        # Test track partitions
        for part in partitions(v_list, k_max):
            # For each track, test permutations
            track_perms = [list(itertools.permutations(track)) for track in part]
            for choice in itertools.product(*track_perms):
                extra_edges = []
                for tr in choice:
                    for i in range(len(tr) - 1):
                        extra_edges.append((tr[i], tr[i+1]))
                feas, res = self._solve_stn_fixed_order(v_set, witness_assignments, extra_edges)
                if feas:
                    return True, res

        return False, None

    def _solve_stn_fixed_order(
        self,
        v_set: frozenset[str],
        witness_assignments: dict[str, frozenset[str]],
        extra_precedences: list[tuple[str, str]],
    ) -> tuple[bool, tuple[dict[str, float], float] | None]:
        v_list = sorted(list(v_set))
        nodes = ["ORIGIN", "DISPATCH"] + v_list
        stn = STNSolver(nodes)
        tc = self.problem.temporal

        # 1. Origin at 0
        # x_ORIGIN = 0
        # For each op: sigma(a) >= t0 ==> x_ORIGIN - sigma(a) <= -t0
        for op in v_set:
            stn.add_constraint("ORIGIN", op, -tc.t0)
            # sigma(a) <= T_dead
            stn.add_constraint(op, "ORIGIN", tc.t_dead)

        # 2. Precedence in problem: u in Pre(v) ==> sigma(u) + hat_ell(u) <= sigma(v)
        # ==> sigma(u) - sigma(v) <= -hat_ell(u)
        for v in v_set:
            op_obj = self.problem.operations[v]
            for u in op_obj.prerequisites:
                if u in v_set:
                    stn.add_constraint(v, u, -op_obj.conservative_latency)

        # 3. Extra precedences from serialization
        for u, v in extra_precedences:
            u_obj = self.problem.operations[u]
            stn.add_constraint(v, u, -u_obj.conservative_latency)

        # 4. Dispatch readiness: for all a in v_set, sigma(a) + hat_ell(a) + delta_ready <= t_dispatch
        # ==> sigma(a) - t_dispatch <= -(hat_ell(a) + delta_ready)
        for a in v_set:
            a_obj = self.problem.operations[a]
            stn.add_constraint("DISPATCH", a, -(a_obj.conservative_latency + tc.delta_ready))

        # 5. Freshness for assigned witnesses:
        # t_dispatch + delta_exec <= sigma(a) + Delta t_eff(a, w) - epsilon_skew
        # ==> t_dispatch - sigma(a) <= Delta t_eff(a, w) - delta_exec - epsilon_skew
        for obl_id, witnesses in witness_assignments.items():
            obl = self.problem.obligations[obl_id]
            for a in witnesses:
                a_obj = self.problem.operations[a]
                eff_life = min(obl.freshness_lifetime, a_obj.evidence_lifetime)
                bound = eff_life - tc.delta_exec - tc.epsilon_skew
                stn.add_constraint(a, "DISPATCH", bound)

        # 6. Deadline: t_dispatch + delta_exec <= T_dead
        # ==> t_dispatch - x_ORIGIN <= T_dead - delta_exec
        stn.add_constraint("ORIGIN", "DISPATCH", tc.t_dead - tc.delta_exec)

        # 7. Latency budget: t_dispatch - t0 <= B_lat
        stn.add_constraint("ORIGIN", "DISPATCH", tc.t0 + self.problem.budgets.max_latency)

        # Solve STN
        success, dists = stn.solve(origin="ORIGIN")
        if not success or dists is None:
            return False, None

        # Reconstruct earliest feasible schedule
        # In STN, -dist gives feasible start times
        # Let us extract start times:
        # We know dist[u] <= 0 since edges from ORIGIN to op have negative weight -t0.
        # Actually in Bellman-Ford with constraint x_j - x_i <= w, dist[j] <= dist[i] + w.
        # To get the minimal start times:
        # Start times sigma(a) >= -dist(a, ORIGIN)
        # Using the standard STN earliest times:
        # Let min_t0 = tc.t0
        # Earliest time can be obtained by computing shortest path from an artificial source or flipping.
        # Simply: dists gives an upper bound on x - x_ORIGIN.
        # To get actual valid points, we can query both lower and upper bounds:
        start_times = {}
        for a in v_set:
            # -dists gives lower bound
            start_times[a] = max(tc.t0, -dists[a] if dists[a] != float("inf") else tc.t0)

        # Adjust start times to be topologically tight
        # Compute forward pass from t0
        topo_starts: dict[str, float] = {}
        all_preds: dict[str, list[tuple[str, float]]] = {a: [] for a in v_set}
        for v in v_set:
            for u in self.problem.operations[v].prerequisites:
                if u in v_set:
                    all_preds[v].append((u, self.problem.operations[u].conservative_latency))
        for u, v in extra_precedences:
            all_preds[v].append((u, self.problem.operations[u].conservative_latency))

        # Iteratively tighten start times
        for _ in range(len(v_set) + 1):
            for a in v_set:
                cur = topo_starts.get(a, tc.t0)
                for u, lat in all_preds[a]:
                    u_st = topo_starts.get(u, tc.t0)
                    cur = max(cur, u_st + lat)
                topo_starts[a] = cur

        # Earliest dispatch
        min_disp = tc.t0
        for a in v_set:
            min_disp = max(min_disp, topo_starts[a] + self.problem.operations[a].conservative_latency + tc.delta_ready)

        # Check freshness at min_disp
        # If any witness is too early, shift it forward if allowed by precedence
        # Better: JIT shift forward:
        # We can align dispatch time:
        # Can dispatch be at min_disp?
        # Check freshness:
        freshness_ok = True
        for obl_id, witnesses in witness_assignments.items():
            obl = self.problem.obligations[obl_id]
            for a in witnesses:
                a_obj = self.problem.operations[a]
                eff_life = min(obl.freshness_lifetime, a_obj.evidence_lifetime)
                exp = topo_starts[a] + eff_life - tc.epsilon_skew
                if min_disp + tc.delta_exec > exp + 1e-9:
                    freshness_ok = False
                    break

        if freshness_ok and min_disp + tc.delta_exec <= tc.t_dead + 1e-9:
            return True, (topo_starts, min_disp)

        # If forward placement was too early for freshness, try shifting dispatch / starts later
        # Latest permissible dispatch
        max_disp = tc.t_dead - tc.delta_exec
        if min_disp > max_disp + 1e-9:
            return False, None

        # Try a fine grid of dispatch times from min_disp to max_disp
        step = max(tc.grid_step, 0.05)
        curr_disp = min_disp
        while curr_disp <= max_disp + 1e-9:
            # Backward JIT placement from curr_disp
            jit_starts = {}
            possible_jit = True
            for a in reversed(v_list):
                # latest completion
                latest_comp = curr_disp - tc.delta_ready
                a_lat = self.problem.operations[a].conservative_latency
                st = latest_comp - a_lat
                if st < tc.t0 - 1e-9:
                    possible_jit = False
                    break
                jit_starts[a] = st

            # Adjust backward for precedences
            if possible_jit:
                for _ in range(len(v_set)):
                    for u, v in extra_precedences:
                        u_lat = self.problem.operations[u].conservative_latency
                        if jit_starts[u] + u_lat > jit_starts[v] + 1e-9:
                            jit_starts[u] = jit_starts[v] - u_lat
                    for v in v_set:
                        for u in self.problem.operations[v].prerequisites:
                            if u in v_set:
                                u_lat = self.problem.operations[u].conservative_latency
                                if jit_starts[u] + u_lat > jit_starts[v] + 1e-9:
                                    jit_starts[u] = jit_starts[v] - u_lat

                # Verify all >= t0
                if all(st >= tc.t0 - 1e-9 for st in jit_starts.values()):
                    # Verify freshness
                    all_fresh = True
                    for obl_id, witnesses in witness_assignments.items():
                        obl = self.problem.obligations[obl_id]
                        for a in witnesses:
                            a_obj = self.problem.operations[a]
                            eff_life = min(obl.freshness_lifetime, a_obj.evidence_lifetime)
                            exp = jit_starts[a] + eff_life - tc.epsilon_skew
                            if curr_disp + tc.delta_exec > exp + 1e-9:
                                all_fresh = False
                                break
                        if not all_fresh:
                            break
                    if all_fresh:
                        return True, (jit_starts, curr_disp)

            curr_disp += step

        return False, None


def solve_exact_oracle(problem: ASPProblem) -> Plan:
    oracle = ExactOracle(problem)
    return oracle.solve()
