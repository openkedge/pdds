"""Baseline 7: Independent Exact Joint Oracle.

Computes the exact minimum-cost joint witness selection and schedule.
"""
from __future__ import annotations
from aas.model import ASPProblem, Plan
from aas.optimization.exact_oracle import solve_exact_oracle


def schedule_b7_exact_oracle(problem: ASPProblem) -> Plan:
    return solve_exact_oracle(problem)
