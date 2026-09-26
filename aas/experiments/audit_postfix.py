"""Check the post-fix evidence counts cited by the AAS manuscript."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path


RAW = Path(__file__).parent / "results" / "raw"


def read(name: str) -> list[dict[str, str]]:
    with (RAW / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def categories(name: str) -> dict[str, Counter[str]]:
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for row in read(name):
        grouped[row["policy_name"]][row["primary_category"]] += 1
    return dict(grouped)


def audit() -> None:
    mode_a = categories("main_comparative_1200inst_mode_a_retrospective.csv")
    mode_b = categories("main_comparative_1200inst_mode_b_enforced_gateway.csv")
    for grouped in (mode_a, mode_b):
        assert len(grouped) == 6
        assert all(sum(counts.values()) == 1200 for counts in grouped.values())
    assert mode_a["B4_FULL_AAS"] == Counter(
        VALID_ADMISSION=966, STALE_FAILURE=121, SAFE_REFUSAL=113
    )
    assert mode_a["B3_STATIC_PARALLEL"] == Counter(
        VALID_ADMISSION=487, STALE_FAILURE=600, SAFE_REFUSAL=113
    )
    assert mode_b["B4_FULL_AAS"] == mode_a["B4_FULL_AAS"]
    assert mode_b["B6_SEPARATE_SCHED"] == Counter(
        VALID_ADMISSION=966, STALE_FAILURE=96,
        CORRELATED_FAILURE=25, SAFE_REFUSAL=113,
    )

    rq3 = read("rq3_optimality_gap.csv")
    assert len(rq3) == 20
    assert all(
        row["oracle_status"] == row["aas_status"] == "OPTIMAL"
        and abs(float(row["oracle_cost"]) - float(row["aas_cost"])) < 1e-9
        for row in rq3
    )

    rq2 = categories("rq2_efd_sweep.csv")
    assert rq2["B4_FULL_AAS"]["PLANNING_INDETERMINATE"] == 2
    rq4 = read("rq4_adaptive_repair.csv")
    triggered = [row for row in rq4 if int(row["aas_repairs"]) > 0]
    assert len(rq4) == 20 and len(triggered) == 14
    assert all(
        row["aas_admitted"] == row["resynth_admitted"] == "False"
        for row in triggered
    )
    print("Post-fix evidence audit passed: 7,200 records per mode; "
          "RQ3 20/20; RQ2 2 indeterminate; RQ4 0/14 triggered admissions.")


if __name__ == "__main__":
    audit()
