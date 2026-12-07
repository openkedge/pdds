# Finite-Horizon Observability and Streaming Complexity of Softmax Attention

Reproducibility code for CAST Paper II by Jun He and Deying Yu. The scripts check finite instances of the paper's observation geometry, counting algorithms, and lower-bound reductions. The proofs in the paper establish the uniform and asymptotic guarantees.

## Run the verification suite

Run these commands from this directory. The scripts use only the Python standard library. The verification run used Python 3.13.9.

```sh
python3 -B scripts/verify_pass2.py --seed 9065
python3 -B scripts/verify_pass3.py --seed 3109
python3 -B scripts/verify_pass4.py --seed 4512
python3 -B scripts/verify_publication.py --seed 61021
```

| Script | Checks |
| --- | --- |
| [Pass 2](scripts/verify_pass2.py) | Attainable suffix masses, public radii, population counters, and probe inversion |
| [Pass 3](scripts/verify_pass3.py) | Frozen branching programs, conditional failure, epoch boundaries, and terminal sampling |
| [Pass 4](scripts/verify_pass4.py) | Query-ball error, exact eligibility thresholds, active subsets, and variable values at zero suffix horizon |
| [Publication](scripts/verify_publication.py) | Exact slot capacities, coordinate clipping, atomic weight conservation, public cutoffs, and integer choices in the growing-dictionary bound |

All four commands should exit successfully. The final script reports 16,416 exact prefix capacities, 1,081,344 coordinate projections, 1,056 query-ball checks, 4,608 zero-key cutoff checks, and 120 hard-instance length checks. Query-ball and cutoff tests sample finitely many cases.

The companion repository folder contains the reproducibility materials for [CAST Paper I](../attention-nonlinear-widths/).
