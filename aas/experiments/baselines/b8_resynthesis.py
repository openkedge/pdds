"""Baseline 8: Full Resynthesis on Every State Change / Fault (Zero Receipt Reuse).

Recomputes the entire assurance plan without incremental receipt-preserving repair.
"""
from __future__ import annotations
from aas.model import ASPProblem, Plan
from aas.optimization.decomposition import solve_decomposed_aas


def schedule_b8_resynthesis(problem: ASPProblem) -> Plan:
    return solve_decomposed_aas(problem)
