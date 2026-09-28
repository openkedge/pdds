# AAS revised evidence manifest

Decision-rule revision (2026-09-27): EFD cuts now expose a decisive $m$-of-$q$ coalition, with one implicit local root per witness. The corrected paired sweep admits 23/30, 25/30, and 0/30 AAS instances at required cuts 1, 2, and 3. The third arm is provably infeasible under the fixed 2-of-$q$ rule. The corrected scaling fixture uses 2-of-$q$ with separate roots and asserts feasibility in all five repetitions per size. Main workload admission counts are unchanged after rerun. Local timing fields were regenerated and vary across runs. This update supersedes the original results interpretation below where they conflict.

Preceding implementation revision: `a2c9488` (`pdds` repository). Current records were regenerated after the decision-rule correction with the `aas/.venv` Python environment. The 1,200 main instances are generated from seeds 1000--2199. The controlled repair trials use seeds 5000--5019; the cut suite uses seeds 6000--6009 per cut type; the paired freshness and diversity studies use seeds 7000--7029 and 8000--8029, respectively.

| Study | Raw record | Unit of pairing | Principal result |
| --- | --- | --- | --- |
| Main Mode A/B | `raw/main_comparative_1200inst_*.csv` | generated instance | AAS 1075/1200 valid in Mode A; 1078/1200 in Mode B |
| Paired sensitivity | `raw/paired_sensitivity.csv` | base scenario and seed | 360 records; operation-keyed latency and injected faults fixed across settings |
| Selected-operation timeouts | `raw/rq4_adaptive_repair_postfix.csv` | same initial plan, seed, and failed operation | 18/20 admitted by reuse, no-reuse, and resynthesis; 0/20 by static |
| Certified cuts | `raw/rq6_cut_refinement.csv` | constructed case and seed | 10 witness-lifetime and 10 precedence cuts; 20/20 oracle cost matches |
| General ablations | `raw/ablations.csv` | generated instance | 30 cases per variant; no repair or refinement activation in this set |
| Bounded oracle | `raw/rq3_optimality_gap.csv` | generated bounded instance | 20/20 cost matches; temporal search partly shared |

Reproduction from `aas/`:

```bash
PYTHONPATH=src .venv/bin/python -m experiments.exp_main_comparative --trials 1200
PYTHONPATH=src .venv/bin/python -m experiments.exp_paired_sensitivity
PYTHONPATH=src .venv/bin/python -m experiments.exp_adaptive_repair --trials 20
PYTHONPATH=src .venv/bin/python -m experiments.exp_refinement_cuts
PYTHONPATH=src .venv/bin/python -m experiments.exp_ablations --trials 30
PYTHONPATH=src .venv/bin/python -m experiments.audit_postfix
PYTHONPATH=src .venv/bin/python -m experiments.export_tables
PYTHONPATH=src .venv/bin/python -m experiments.export_figures
```

The archived local-process computation times vary across reruns. Admission classifications, committed cost, selected cuts, and the explicit audit assertions are the primary reproducibility checks. The old unpaired RQ1/RQ2 CSVs and `rq4_adaptive_repair.csv` are historical and are not the source of current manuscript claims.
