"""Algorithm 1: Backward Just-In-Time (JIT) Temporal Scheduler."""
from __future__ import annotations
from typing import Mapping, Sequence
from aas.model import ASPProblem


class TemporalScheduleResult:
    def __init__(
        self,
        is_feasible: bool,
        start_times: dict[str, float] | None = None,
        dispatch_time: float = 0.0,
        failure_reason: str = "",
        critical_path_latency: float = 0.0,
    ):
        self.is_feasible = is_feasible
        self.start_times = start_times or {}
        self.dispatch_time = dispatch_time
        self.failure_reason = failure_reason
        self.critical_path_latency = critical_path_latency


def compute_critical_path(
    v_set: frozenset[str],
    operations_map: Mapping[str, Any],
    guard: float = 0.0,
) -> float:
    """Compute longest directed path in precedence graph."""
    v_list = list(v_set)
    in_degree = {u: 0 for u in v_list}
    adj: dict[str, list[str]] = {u: [] for u in v_list}
    for u in v_list:
        op = operations_map[u]
        for pre in op.prerequisites:
            if pre in v_set:
                adj[pre].append(u)
                in_degree[u] += 1

    dist = {u: operations_map[u].conservative_latency + guard for u in v_list}
    queue = [u for u in v_list if in_degree[u] == 0]
    while queue:
        curr = queue.pop(0)
        for succ in adj[curr]:
            w = operations_map[succ].conservative_latency + guard
            if dist[curr] + w > dist[succ]:
                dist[succ] = dist[curr] + w
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                queue.append(succ)

    return max(dist.values()) if dist else 0.0


def solve_backward_jit(
    problem: ASPProblem,
    selected_operations: frozenset[str],
    witness_assignments: Mapping[str, frozenset[str]],
) -> TemporalScheduleResult:
    """Execute Algorithm 1 directly as documented in the manuscript."""
    tc = problem.temporal
    k_max = problem.budgets.k_max
    v_set = selected_operations
    if not v_set:
        return TemporalScheduleResult(is_feasible=True, dispatch_time=tc.t0)

    # 1. Compute Critical Path
    t_cp = compute_critical_path(v_set, problem.operations, tc.epsilon_guard)
    t_min = tc.t0 + t_cp + tc.delta_ready
    t_max = tc.t_dead - tc.delta_exec

    if t_min > t_max + 1e-9:
        return TemporalScheduleResult(
            is_feasible=False,
            failure_reason=(
                f"Critical path ({t_cp:.3f}) + delta_ready ({tc.delta_ready:.3f}) "
                f"exceeds available window ({t_max - tc.t0:.3f})."
            ),
            critical_path_latency=t_cp,
        )

    # Identify manifest witness operations
    v_manifest = set()
    for obl_id, witnesses in witness_assignments.items():
        v_manifest.update(witnesses)

    # Topological sorting of v_set
    in_degree = {u: 0 for u in v_set}
    adj: dict[str, list[str]] = {u: [] for u in v_set}
    for u in v_set:
        for pre in problem.operations[u].prerequisites:
            if pre in v_set:
                adj[pre].append(u)
                in_degree[u] += 1

    queue = [u for u in v_set if in_degree[u] == 0]
    topo_order: list[str] = []
    while queue:
        curr = queue.pop(0)
        topo_order.append(curr)
        for succ in adj[curr]:
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                queue.append(succ)

    reverse_topo = list(reversed(topo_order))

    # Grid search over candidate dispatch targets
    grid_step = max(tc.grid_step, 0.01)
    num_steps = max(1, int(round((t_max - t_min) / grid_step)))

    for step in range(num_steps + 1):
        t_target = t_min + step * grid_step
        if t_target > t_max + 1e-9:
            break

        feasible = True
        t_latest: dict[str, float] = {u: t_target - tc.delta_ready for u in v_set}
        sigma: dict[str, float] = {}

        for u in reverse_topo:
            # Succ bound
            for succ in adj[u]:
                t_latest[u] = min(t_latest[u], sigma[succ])

            sigma[u] = t_latest[u] - problem.operations[u].conservative_latency - tc.epsilon_guard

            if sigma[u] < tc.t0 - 1e-9:
                feasible = False
                break

            if u in v_manifest:
                # Find minimum lifespan across supported obligations
                min_life = float("inf")
                for obl_id, w_set in witness_assignments.items():
                    if u in w_set:
                        obl = problem.obligations[obl_id]
                        eff = min(obl.freshness_lifetime, problem.operations[u].evidence_lifetime)
                        if eff < min_life:
                            min_life = eff

                t_exp = sigma[u] + min_life - tc.epsilon_skew
                if t_target + tc.delta_exec > t_exp + 1e-9:
                    feasible = False
                    break

        if feasible and k_max is not None:
            # Check interval concurrency
            time_points: set[float] = set()
            for u in v_set:
                time_points.add(sigma[u])
                time_points.add(sigma[u] + problem.operations[u].conservative_latency)

            sorted_times = sorted(list(time_points))
            max_c = 0
            for i in range(len(sorted_times) - 1):
                t_mid = (sorted_times[i] + sorted_times[i+1]) / 2.0
                c = sum(1 for u in v_set if sigma[u] <= t_mid < sigma[u] + problem.operations[u].conservative_latency)
                if c > max_c:
                    max_c = c

            if max_c > k_max:
                feasible = False

        if feasible:
            return TemporalScheduleResult(
                is_feasible=True,
                start_times=sigma,
                dispatch_time=t_target,
                critical_path_latency=t_cp,
            )

    return TemporalScheduleResult(
        is_feasible=False,
        failure_reason="Backward JIT found no placement satisfying epoch, freshness, or concurrency bounds.",
        critical_path_latency=t_cp,
    )
