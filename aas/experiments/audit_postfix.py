"""Fail-fast audit of the evidence cited by the current AAS manuscript."""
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
    assert mode_a["B4_FULL_AAS"] == Counter(VALID_ADMISSION=1075, STALE_FAILURE=12, SAFE_REFUSAL=113)
    assert mode_a["B5_CONSTRAINT_FORWARD"] == Counter(VALID_ADMISSION=647, STALE_FAILURE=440, SAFE_REFUSAL=113)
    assert mode_b["B4_FULL_AAS"] == Counter(VALID_ADMISSION=1078, STALE_FAILURE=9, SAFE_REFUSAL=113)

    rq3 = read("rq3_optimality_gap.csv")
    assert len(rq3) == 20
    assert all(row["oracle_status"] == row["aas_status"] == "OPTIMAL"
               and abs(float(row["oracle_cost"]) - float(row["aas_cost"])) < 1e-9 for row in rq3)

    rq4 = read("rq4_adaptive_repair_postfix.csv")
    assert len(rq4) == 20 and all(int(row["aas_repairs"]) > 0 for row in rq4)
    assert [sum(row[f"{mode}_admitted"] == "True" for row in rq4)
            for mode in ("aas", "no_reuse", "resynth", "static")] == [18, 18, 18, 0]
    assert sum(float(row["aas_cost"]) for row in rq4) < sum(float(row["no_reuse_cost"]) for row in rq4)

    cuts = read("rq6_cut_refinement.csv")
    assert len(cuts) == 20
    assert Counter(row["cut_types"] for row in cuts) == Counter(
        CERTIFIED_WITNESS_LIFETIME=10, STRUCTURAL_PRECEDENCE=10)
    assert all(row["no_refinement_feasible"] == "False"
               and row["refined_status"] == row["oracle_status"] == "OPTIMAL"
               and abs(float(row["refined_cost"]) - float(row["oracle_cost"])) < 1e-9 for row in cuts)

    scaling = read("rq6_scalability.csv")
    assert len(scaling) == 7 and all(int(row["feasible_repetitions"]) == 5 for row in scaling)

    paired = read("paired_sensitivity.csv")
    assert len(paired) == 360
    by_base: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in paired:
        by_base[(row["study"], row["base_id"])].append(row)
    assert len(by_base) == 60
    assert all(len(rows) == 6 and len({r["latency_draw_hash"] for r in rows}) == 1
               and len({r["fault_domains"] for r in rows}) == 1 for rows in by_base.values())
    impossible_cut = [row for row in paired if row["study"] == "diversity"
                      and row["policy"] == "B4_FULL_AAS" and row["parameter"] == "3"]
    assert len(impossible_cut) == 30
    assert all(row["category"] == "SAFE_REFUSAL" and row["admitted"] == "False"
               for row in impossible_cut)

    assert len(read("ablations.csv")) == 210
    print("Evidence audit passed: 14,400 primary records, 360 paired sensitivity records, "
          "20 repair trials, 20 cut cases, and 20 oracle comparisons.")


if __name__ == "__main__":
    audit()
