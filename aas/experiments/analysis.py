"""Statistical Analysis, Summary Aggregation, and Metrics Computation."""
from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd
from typing import Any
from scipy import stats


def compute_bootstrap_ci(data: Sequence[float], num_resamples: int = 1000, ci: float = 0.95) -> tuple[float, float]:
    """Compute bootstrap confidence interval for the mean."""
    if len(data) == 0:
        return (0.0, 0.0)
    arr = np.array(data)
    if len(arr) == 1 or np.all(arr == arr[0]):
        return (float(arr[0]), float(arr[0]))
    boot = stats.bootstrap((arr,), np.mean, n_resamples=num_resamples, confidence_level=ci, method="percentile")
    return (float(boot.confidence_interval.low), float(boot.confidence_interval.high))


def summarize_comparative_df(df: pd.DataFrame) -> dict[str, Any]:
    """Produce comprehensive manuscript-aligned summary for a comparative evaluation run."""
    summary: dict[str, Any] = {}
    policies = df["policy_name"].unique()

    for pol in policies:
        pdf = df[df["policy_name"] == pol]
        total_n = len(pdf)
        if total_n == 0:
            continue

        # Integer counts
        valid_admissions = int((pdf["primary_category"] == "VALID_ADMISSION").sum())
        stale_failures = int((pdf["primary_category"] == "STALE_FAILURE").sum())
        correlated_failures = int((pdf["primary_category"] == "CORRELATED_FAILURE").sum())
        safe_refusals = int((pdf["primary_category"] == "SAFE_REFUSAL").sum())
        deadline_exceeded = int((pdf["primary_category"] == "DEADLINE_EXCEEDED").sum())
        budget_exhausted = int((pdf["primary_category"] == "BUDGET_EXHAUSTED").sum())
        quorum_deficient = int((pdf["primary_category"] == "QUORUM_DEFICIENT").sum())

        # Success-conditional metrics (trials reaching valid admission)
        admitted_df = pdf[pdf["is_admitted"] == True]
        latencies = admitted_df["execution_latency"].tolist() if len(admitted_df) > 0 else pdf["execution_latency"].tolist()
        costs = admitted_df["total_cost"].tolist() if len(admitted_df) > 0 else pdf["total_cost"].tolist()
        ctrl_ms = pdf["controller_wallclock_ms"].tolist()
        replan_ms = pdf["replan_wallclock_ms"].tolist()

        mean_lat = float(np.mean(latencies)) if latencies else 0.0
        p50_lat = float(np.median(latencies)) if latencies else 0.0
        p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0
        p99_lat = float(np.percentile(latencies, 99)) if len(latencies) >= 100 else p95_lat
        lat_ci = compute_bootstrap_ci(latencies) if len(latencies) > 2 else (mean_lat, mean_lat)

        mean_cost = float(np.mean(costs)) if costs else 0.0
        mean_replan = float(np.mean(replan_ms)) if replan_ms else 0.0
        mean_ctrl_ms = float(np.mean(ctrl_ms)) if ctrl_ms else 0.0

        summary[pol] = {
            "total_trials": total_n,
            "valid_admissions_count": valid_admissions,
            "valid_admissions_pct": round(valid_admissions / total_n * 100.0, 2),
            "stale_failures_count": stale_failures,
            "stale_failures_pct": round(stale_failures / total_n * 100.0, 2),
            "correlated_failures_count": correlated_failures,
            "correlated_failures_pct": round(correlated_failures / total_n * 100.0, 2),
            "safe_refusals_count": safe_refusals,
            "safe_refusals_pct": round(safe_refusals / total_n * 100.0, 2),
            "other_failures_count": total_n - (valid_admissions + stale_failures + correlated_failures + safe_refusals),
            "mean_latency_sec": round(mean_lat, 2),
            "p50_latency_sec": round(p50_lat, 2),
            "p95_latency_sec": round(p95_lat, 2),
            "p99_latency_sec": round(p99_lat, 2),
            "latency_ci_95": (round(lat_ci[0], 2), round(lat_ci[1], 2)),
            "mean_cost_dollars": round(mean_cost, 4),
            "mean_replan_ms": round(mean_replan, 2),
            "mean_controller_ms": round(mean_ctrl_ms, 2),
        }

    return summary


def analyze_raw_file(csv_filepath: str) -> dict[str, Any]:
    df = pd.read_csv(csv_filepath)
    return summarize_comparative_df(df)
