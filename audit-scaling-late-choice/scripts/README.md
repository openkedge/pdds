# Verification & Figure-Source Package — *The Cost of Late Choice*

This directory bundles all executable verification scripts, figure sources, pinned numerical tables, exact integer certificates, and SHA-256 digests (`SHA256SUMS`) for the manuscript.

## Quick Verification

From `scaling-law/paper/`:

```bash
make verify
```

or directly:

```bash
bash scripts/verify_all.sh
```

`verify_all.sh` validates `SHA256SUMS`, copies inputs into a clean temporary directory (preserving pinned `certificates.json`), and separates **exact integer / combinatorial checks** from **floating-point solver estimates**.

## Separation of Exact Integer Conclusions vs.\ Floating-Point Solver Estimates

| Category | Scripts | Method & Tolerances |
| :--- | :--- | :--- |
| **Pure integer / exact rational** | `claim_check.py`, `verify_certificates.py`, `frontier_review.py` (partitions, switches, $K=5$ counts), `check.py` (`Fraction`), `duplicate_check.py`, `screen.py` | Zero floating-point comparisons for individual ($20/21$, weight $\le 8$ + Task 220 dual $D=241$) and common ($9/21$, $259$ duals over all $352{,}716$ ten-claim subsets) $1$-bit counts; exact $2^{19}$ binary partition enumeration; exact enumeration of all $20$ panels and $400$ ordered panel pairs; complete duplicate-representative audit. |
| **Exact integer counts + FP inversion** | `verify.py` (12-role menus, Gram/Tur\'an), `rates.py` ($K \le 256$), `extremal.py` (`sharp()`, $K \le 512$), `window_check.py` ($K=64$) | Discrete binomial/hypergeometric counts computed in exact integer arithmetic; Legendre inversions via `scipy.optimize.brentq` (`xtol=1e-13` in `rates.py`/`extremal.py`/`window_check.py`, `xtol=1e-14` in `verify.py` `inv`, SciPy default `xtol=2e-12`/`rtol=8.88e-16` in `verify.py` `frontier()`). |
| **SciPy FP PMFs + FP optimization** | `extremal.py` (`window()`, $K \le 16{,}384$), `precision_check.py`, `verify.py` (`rare()`), `policy.py` (HiGHS LP), `equation10_review.py`, `replay.py`, `replay_review.py`, `shared_signal.py`, `robustness.py` | `scipy.stats.binom.pmf` / `hypergeom.pmf` (integer-count cross-checks in `precision_check.py` confirm Tables 6--7 at displayed precision, plus exact-fraction Proposition 10 correlated-flag check); HiGHS LP (`policy.py`); `SLSQP` (`ftol=1e-14`) with primal/dual optimality gaps and `brentq` (`xtol=1e-15`/`1e-14`) in `replay_review.py`. |
| **Figure sources** | `verify.py` (`frontier.pdf`), `plot.py` (`replay_figure.pdf`), `plot_review.py` (`replay_diagnostic.pdf`), plus TikZ sources in `../figures/` | Requires `matplotlib>=3.9`. Pre-built PDF figures are committed in `../figures/` so `make check` builds the manuscript without Python. |

## Input Provenance & Redistribution Notice

`observations.csv` (SHA-256 `07bc79c3eebd18124261e3d19ea6327bc2ec3c2c0e10f3d5ca6b34e5763b0bb2`) and `equivalences.csv` (SHA-256 `ccde613d5ac439e68417df18f77a433e54c42427f51fc195726850b63d99abd9`) contain numerical verdict indicators and integer identifiers derived from the public Multi-Agent Verification archive (`runs/example_math_gemini-1.5-flash.zip`, commit `f1205c4315e13ebffc69b1f60963f71876da2294`; Lifshitz, McIlraith, & Du, 2025). No generated text or model calls are included. Review upstream redistribution terms before publishing a standalone archive.
