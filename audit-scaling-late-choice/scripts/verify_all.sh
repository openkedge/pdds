#!/usr/bin/env bash
# Clean-directory verification driver for "The Cost of Late Choice".
# Copies scripts and inputs to an isolated temporary directory so certificates.json
# and repository files are never overwritten. Separates exact integer checks from
# floating-point solver estimates, and reports any skipped figure-rendering steps.
set -euo pipefail

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg

echo "=== [1/4] Verifying SHA-256 checksums ==="
(cd "$SRC_DIR" && shasum -a 256 -c SHA256SUMS)

cp -R "$SRC_DIR"/* "$TMP_DIR/"
cd "$TMP_DIR"

echo ""
echo "=== [2/4] Exact integer certificates and combinatorial checks (no solver optimization) ==="
echo "--- claim_check.py (pure integer individual 1-bit certificates, Task 220 dual, duplicate audit) ---"
python3 claim_check.py
echo "--- verify_certificates.py (pure integer 9-claim witness & 259 dual exclusions) ---"
python3 verify_certificates.py
echo "--- frontier_review.py (exact 2^19 binary partitions, tie-rule sensitivity, K=5 geometry) ---"
python3 frontier_review.py
echo "--- duplicate_check.py (duplicate-text representative sensitivity) ---"
python3 duplicate_check.py
echo "--- screen.py --test (offline operational screening unit tests) ---"
python3 screen.py --test

echo ""
echo "=== [3/4] Synthetic numerical & solver checks (floating-point / LP / root-finding) ==="
echo "--- equation10_review.py (direct Eq. (10) test at achieved a + row means of T and G) ---"
python3 equation10_review.py
echo "--- verify.py (12-role frontiers, noisy flags, Gram/Turan, sparse kernels, rare-event) ---"
python3 verify.py
echo "--- rates.py (3-regime scaling K=8..256) ---"
python3 rates.py
echo "--- policy.py (Theorem 7 LP primal-dual & random games) ---"
python3 policy.py
echo "--- extremal.py (Theorem 8 all 512 3x3 games & Theorem 9 window sweeps) ---"
python3 extremal.py
echo "--- window_check.py (K=64 exact integer kink diagnostic) ---"
python3 window_check.py
echo "--- precision_check.py (Tables 6-7 integer-count precision & Prop. 10 correlated-flag counterexample) ---"
python3 precision_check.py
echo "--- replay.py (MAV archival replay & paired task bootstrap) ---"
python3 replay.py
echo "--- check.py (exact Fraction verification of primary replay & 1-role bit) ---"
python3 check.py
echo "--- replay_review.py (fixed-menu L_sat, Task 220 1-bit primal/dual bracket) ---"
python3 replay_review.py

echo ""
echo "=== [4/4] Optional figure regeneration (requires matplotlib) ==="
if python3 -c "import matplotlib" 2>/dev/null; then
  python3 plot.py
  python3 plot_review.py
  echo "OK: Regenerated frontier.pdf, replay_figure.pdf, and replay_diagnostic.pdf in temp dir."
else
  echo "SKIPPED: matplotlib not installed; plot.py, plot_review.py, and frontier.pdf rendering skipped."
fi

echo ""
echo "=== Note on optional re-search ==="
echo "To re-run common-channel search and duplicate variant robustness (overwrites certificates.json in temp copy):"
echo "  Run shared_signal.py / robustness.py in a temporary copy (not run by default to preserve pinned certificates.json)."
echo "All executed checks passed."
