# The Cost of Late Choice: How Audit Guarantees Scale in Multi-Agent Systems

Reproducibility package, exact integer certificates, verification suite, and figure sources for:

> **Jun He and Deying Yu** (OpenKedge Research), *"The Cost of Late Choice: How Audit Guarantees Scale in Multi-Agent Systems"* (2026).

---

## Contents

- `scripts/` — Complete verification suite, exact integer certificates (`certificates.json`), pinned archival inputs (`observations.csv`, `equivalences.csv`), SHA-256 digests (`SHA256SUMS`), and clean-directory runner (`verify_all.sh`). See [scripts/README.md](scripts/README.md) for the script-by-script breakdown separating pure integer/combinatorial checks from floating-point solver estimates.
- `figures/` — Pre-built PDF figures (`frontier.pdf`, `replay_figure.pdf`, `replay_diagnostic.pdf`) and TikZ figure sources (`fig_order_of_play.tex`, `fig2_scaling_regimes.tex`, `fig_window_transition.tex`, `fig_replay_diagnostic.tex`).
- `requirements.txt` — Python dependencies (`numpy`, `scipy`; `matplotlib>=3.9` optional for regenerating PDF figures).

---

## Quick Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/verify_all.sh
```

`verify_all.sh` validates `scripts/SHA256SUMS`, copies all inputs into an isolated temporary directory (preserving pinned `certificates.json`), and executes:

1. **Pure integer / exact rational checks** (`claim_check.py`, `verify_certificates.py`, `frontier_review.py`, `duplicate_check.py`, `screen.py --test`) — zero floating-point comparisons for individual $1$-bit certificates ($20/21$), the $9$-claim common-channel witness and $259$ dual exclusions over all $\binom{21}{10} = 352{,}716$ ten-claim subsets, exact $2^{19}$ binary partition enumeration, and duplicate-text representative audits.
2. **Synthetic numerical & solver checks** (`equation10_review.py`, `verify.py`, `rates.py`, `policy.py`, `extremal.py`, `window_check.py`, `precision_check.py`, `replay.py`, `check.py`, `replay_review.py`) — 12-role menus, noisy-flag Neyman--Pearson checks, incidence-Gram & Turán identities, three-regime scaling ($K \le 256$), Theorem 7 LP primal--dual checks, Theorem 8 exhaustive $3 \times 3$ binary games, Theorem 9 critical-window sweeps, and Multi-Agent Verification archival replay.
3. **Optional figure regeneration** (`plot.py`, `plot_review.py`) when `matplotlib` is installed.

---

## Input Provenance

`scripts/observations.csv` and `scripts/equivalences.csv` contain only numerical verdict indicators and integer identifiers derived from the public Multi-Agent Verification archive (`runs/example_math_gemini-1.5-flash.zip`, commit `f1205c4315e13ebffc69b1f60963f71876da2294`; Lifshitz, McIlraith, & Du, 2025). No generated text, live model calls, or external network requests are performed.
