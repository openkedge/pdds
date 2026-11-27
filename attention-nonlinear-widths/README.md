# Append-Observational Geometry and Nonlinear Widths of Softmax Attention States

Reproducible numerical validation and figure-generation code for:

> **Append-Observational Geometry and Nonlinear Widths of Softmax Attention States**  
> Jun He and Deying Yu (OpenKedge LLC)

## Contents

- `scripts/generate_validation_figures.py` — 50-digit `mpmath` evaluation and TikZ vector generator for:
  - **Figure 2(a):** Hidden historical mass gap ($D = 1$, $\hat{D} = 10$, $F \equiv M$), relaxed peak $t^* = \sqrt{10}$, ceiling construction $n = \lceil t^* \rceil = 4$, and universal $8/9$ floor (Lemma 3, Corollary 14).
  - **Figure 2(b):** Exact $L = 16$ circular softmax spectral separation $\varepsilon_-(\kappa), \varepsilon_+(\kappa)$ versus small-$\kappa$ asymptotics (Proposition 16, cross-checked via 50-digit Fourier–Bessel series and direct DFT to $< 10^{-15}$).
  - **Figure 2(c):** Collective compression gain $G_C(B) = B(s+p)/(s+Bp)$ for $s/p \in \{1, 3, 7\}$ (Theorem 15).
  - **Appendix C / Table 6:** Quantitative Vandermonde Jacobian conditioning ($\mu$, $a_{\max}$, $\varepsilon_{\mathrm{hm}}/M$) and open-loop horizon ($H_*$) for $L \in \{2, 3, 4, 6\}$ under fixed-budget and fixed-step regimes, cross-checked to $\|JJ^{-1} - I\|_\infty < 10^{-40}$.
- `data/` — Generated CSV tables (`panel_a_hidden_mass.csv`, `panel_b_spectral_gap.csv`, `panel_c_collective_gain.csv`, `conditioning_examples.csv`) and summary JSON (`validation_summary.json`).
- `figures/validation_panels.tex` — Auto-generated pure TikZ 3-panel vector graphic (Figure 2).

## Reproduction

Requires Python 3.10+ with `mpmath` and `numpy`:

```bash
pip install mpmath numpy
python3 scripts/generate_validation_figures.py
```

These scripts generate purely analytical/numerical illustrations of the proved theorems in the manuscript; they are not empirical LLM benchmarks.
