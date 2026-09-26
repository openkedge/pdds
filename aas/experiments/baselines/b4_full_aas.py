"""Baseline 4 / Proposed: Full AAS Scheduler.

Uses decomposed logic-based Benders decomposition (LBBD) with joint EFD-temporal
conflict cuts, backward JIT scheduling, and closed-loop adaptive repair.
"""
from __future__ import annotations
from aas.model import ASPProblem, Plan
from aas.optimization.decomposition import solve_decomposed_aas


def schedule_b4_full_aas(problem: ASPProblem) -> Plan:
    return solve_decomposed_aas(problem)
