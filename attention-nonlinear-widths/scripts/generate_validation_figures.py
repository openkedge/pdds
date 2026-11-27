#!/usr/bin/env python3
"""
Reproducible numerical generation of mathematical validation panels for:
  "Append-Observational Geometry and Nonlinear Widths of Softmax Attention States"
  (Jun He and Deying Yu, OpenKedge LLC).

Generates:
  - data/panel_a_hidden_mass.csv
  - data/panel_b_spectral_gap.csv
  - data/panel_c_collective_gain.csv
  - data/conditioning_examples.csv
  - data/validation_summary.json
  - figures/validation_panels.tex  (pure TikZ vector illustration)

Precision and plotting conventions:
  - Circular softmax eigenvalues are computed at 50 decimal digits of precision
    (mpmath.mp.dps = 50) via the aliased Fourier-Bessel series (H_alias = 12,
    so neglected terms are < 10^-200 for kappa <= 12) and cross-checked against
    the direct 50-digit DFT of the circular softmax kernel to < 10^-15.
  - Panel B plots unnormalized thresholds eps_+, eps_- (for a = b = 1, admissible
    when M >= 2 + max_i |beta_i|) over kappa in [0.2, 12.0] on a log10 vertical
    axis spanning [10^-6, 10^0]. An axis plotting floor at 10^-6 is applied in
    ay_b (inactive on all exact curve points, since min eps_+(kappa) ~ 1.49e-6
    at kappa = 0.2), and small-kappa asymptotic curves are truncated where <= 0.95.

These are purely analytical/numerical mathematical illustrations of the proved
theorems (Lemma 3, Theorem 13 & Corollary 14, Proposition 16, Theorem 15, and
Appendix C). They are NOT empirical LLM experiments.
"""

import csv
import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 50  # 50 decimal digits for exact modified Bessel series and DFT cross-check

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def circular_eigenvalue_exact(n: int, kappa: float, L: int = 16, H_alias: int = 12) -> float:
    """Exact circulant eigenvalue lambda_n(kappa) via 50-digit Fourier-Bessel series."""
    k = mp.mpf(kappa)
    num = mp.fsum(mp.besseli(abs(n + h * L), k) for h in range(-H_alias, H_alias + 1))
    den = mp.fsum(mp.besseli(abs(h * L), k) for h in range(-H_alias, H_alias + 1))
    return float(num / den)


def circular_eigenvalue_dft(n: int, kappa: float, L: int = 16) -> float:
    """Direct 50-digit DFT of the circular softmax row e^{kappa cos(2*pi*j/L)}."""
    k = mp.mpf(kappa)
    weights = [mp.exp(k * mp.cos(2 * mp.pi * j / L)) for j in range(L)]
    denom = mp.fsum(weights)
    num = mp.fsum(weights[j] * mp.cos(2 * mp.pi * n * j / L) for j in range(L))
    return float(num / denom)


def generate_panel_a():
    """Panel A: Hidden historical mass (D=1, D_hat=10, M=1, constant output F=M)."""
    D, D_hat, M = 1.0, 10.0, 1.0
    t_star = math.sqrt(D * D_hat)  # sqrt(10) ~ 3.16227766
    n_floor = math.floor(t_star)   # 3 (best integer suffix; 27/26 ~ 1.03846)
    n_ceil = math.ceil(t_star)     # 4 (ceiling proof construction; 36/35 ~ 1.02857)

    def disc(t: float) -> float:
        return 2.0 * M * abs(D - D_hat) * t / ((D + t) * (D_hat + t))

    # Smooth grid on t in [0, 20]
    ts = sorted(set(
        [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, float(n_floor), t_star, 3.5, float(n_ceil), 5.0]
        + list(np.linspace(0.0, 20.0, 161))
    ))
    rows = [{"t": round(t, 8), "discrepancy_over_M": round(disc(t) / M, 10)} for t in ts if t <= 20.0 + 1e-12]

    with open(DATA_DIR / "panel_a_hidden_mass.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "discrepancy_over_M"])
        w.writeheader()
        w.writerows(rows)

    peak_relaxed = disc(t_star)
    peak_floor = disc(float(n_floor))
    peak_integer = disc(float(n_ceil))
    ratio_int_to_relaxed = peak_integer / peak_relaxed
    assert ratio_int_to_relaxed >= 8.0 / 9.0

    # Also verify universal 8/9 bound across a grid of (z, c)
    worst_ratio = 1.0
    for z in np.logspace(-3, 3, 200):
        for c in np.linspace(1.0, 2.0, 101):
            r = c * (1.0 + z) ** 2 / ((1.0 + c * z) * (z + c))
            if r < worst_ratio:
                worst_ratio = r
    assert worst_ratio >= 8.0 / 9.0 - 1e-12

    return rows, {
        "D": D,
        "D_hat": D_hat,
        "t_star": t_star,
        "n_floor": n_floor,
        "n_ceil": n_ceil,
        "peak_relaxed_over_M": peak_relaxed / M,
        "peak_floor_over_M": peak_floor / M,
        "peak_ceil_over_M": peak_integer / M,
        "ratio_ceil_to_relaxed": ratio_int_to_relaxed,
        "theoretical_lower_ratio": 8.0 / 9.0,
        "grid_min_ratio": worst_ratio,
    }


def generate_panel_b():
    """Panel B: Exact L=16 collective spectral separation vs. small-kappa asymptotics."""
    L = 16
    a, b = 1.0, 1.0

    # Cross-check Fourier-Bessel series against direct 50-digit DFT
    for kap_chk in (0.2, 1.0, 5.0, 7.83255005, 12.0):
        for n_chk in (1, 2, 4, 5):
            v_fb = circular_eigenvalue_exact(n_chk, kap_chk, L=L)
            v_dft = circular_eigenvalue_dft(n_chk, kap_chk, L=L)
            assert abs(v_fb - v_dft) < 1e-15, f"Mismatch at kappa={kap_chk}, n={n_chk}"

    kappas = sorted(set(
        list(np.linspace(0.2, 2.0, 19)) + list(np.linspace(2.0, 12.0, 101))
    ))
    rows = []
    for kap in kappas:
        l1 = circular_eigenvalue_exact(1, float(kap), L=L)
        l2 = circular_eigenvalue_exact(2, float(kap), L=L)
        l4 = circular_eigenvalue_exact(4, float(kap), L=L)
        l5 = circular_eigenvalue_exact(5, float(kap), L=L)
        t_sh = math.sqrt(2.0 / L) * l4
        t_priv = math.sqrt(2.0 / L) * l5
        eps_plus = a * t_sh + b * t_priv
        eps_minus = (1.0 / math.sqrt(L)) * min(a * l1, b * l2)
        # Small-kappa leading asymptotics: lambda_n ~ (kappa/2)^n / n!
        eps_plus_asym = a * math.sqrt(2.0 / L) * ((kap / 2.0) ** 4 / math.factorial(4))
        eps_minus_asym = (1.0 / math.sqrt(L)) * b * ((kap / 2.0) ** 2 / math.factorial(2))
        rows.append({
            "kappa": round(float(kap), 6),
            "lambda_1": l1,
            "lambda_2": l2,
            "lambda_4": l4,
            "lambda_5": l5,
            "eps_plus": eps_plus,
            "eps_minus": eps_minus,
            "ratio_plus_over_minus": eps_plus / eps_minus,
            "eps_plus_asym": eps_plus_asym,
            "eps_minus_asym": eps_minus_asym,
        })

    # Verify exact curves stay strictly above the 10^-6 plotting floor on [0.2, 12.0]
    assert min(r["eps_plus"] for r in rows) > 1e-6
    assert min(r["eps_minus"] for r in rows) > 1e-6

    with open(DATA_DIR / "panel_b_spectral_gap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Locate numerically observed crossing kappa_cross in [0.2, 12.0] via 50-digit bisection
    lo, hi = mp.mpf("1.0"), mp.mpf("12.0")
    for _ in range(120):
        mid = (lo + hi) / 2
        l1 = mp.mpf(circular_eigenvalue_exact(1, float(mid), L=L))
        # Direct high-precision DFT evaluation for 50-digit root accuracy
        weights = [mp.exp(mid * mp.cos(2 * mp.pi * j / L)) for j in range(L)]
        denom = mp.fsum(weights)
        lam = lambda m: mp.fsum(weights[j] * mp.cos(2 * mp.pi * m * j / L) for j in range(L)) / denom
        ep = mp.sqrt(mp.mpf(2) / L) * (lam(4) + lam(5))
        em = mp.mpf("0.25") * min(lam(1), lam(2))
        if ep < em:
            lo = mid
        else:
            hi = mid
    kappa_cross = float((lo + hi) / 2)

    return rows, {
        "L": L,
        "a": a,
        "b": b,
        "admissibility_condition": "M >= 2 + max_i |beta_i|",
        "evaluated_kappa_range": [0.2, 12.0],
        "kappa_cross_observed": kappa_cross,
        "eps_cross_observed": 0.25 * circular_eigenvalue_exact(2, kappa_cross, L),
        "eps_plus_at_0_2": rows[0]["eps_plus"],
        "eps_plus_at_1": circular_eigenvalue_exact(4, 1.0, L) * math.sqrt(2.0 / L)
        + circular_eigenvalue_exact(5, 1.0, L) * math.sqrt(2.0 / L),
        "eps_minus_at_1": 0.25 * circular_eigenvalue_exact(2, 1.0, L),
        "plotting_floor_y": 1e-6,
        "exact_curves_clipped": False,
    }


def generate_panel_c():
    """Panel C: Collective compression gain G_C(B) = B(s+p)/(s+Bp) for s/p in {1, 3, 7}."""
    ratios = [1, 3, 7]
    Bs = list(range(1, 33))
    rows = []
    for B in Bs:
        row = {"B": B}
        for r in ratios:
            # s = r, p = 1 -> G_C(B) = B*(r+1)/(r + B)
            row[f"G_C_ratio_{r}"] = round(B * (r + 1.0) / (r + B), 8)
        rows.append(row)

    with open(DATA_DIR / "panel_c_collective_gain.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    return rows, {
        "ratios_s_over_p": ratios,
        "saturation_limits": {str(r): 1 + r for r in ratios},
        "B_max": 32,
    }


def generate_conditioning_examples():
    """Appendix C: Quantitative conditioning and horizon examples for Theorem 13 & Corollary 14.

    Evaluates canonical uniformly spaced positive interior keys k_j^0 = j/(L+1) * K_max
    for L in {2, 3, 4, 6} under two regimes:
      1. Fixed score budget: K_max = 1, Q_max = 1 (h = 1/L, rho = Q_max * K_max = 1).
      2. Fixed probe step:   K_max = 1, h = 1     (Q_max = L, rho = Q_max * K_max = L).
    All matrix inversions and infinity-operator norms are computed at 50-digit precision
    (mpmath.mp.dps = 50) and cross-checked against J * J^{-1} = I to < 10^-40.
    """
    regimes = [
        ("fixed_budget", "Fixed score budget (K_max=1, Q_max=1, h=1/L)", lambda L: (mp.mpf("1"), mp.mpf("1") / L)),
        ("fixed_step", "Fixed probe step (K_max=1, h=1, Q_max=L)", lambda L: (mp.mpf("1"), mp.mpf("1"))),
    ]
    rows = []
    for regime_id, regime_label, cfg in regimes:
        for L in (2, 3, 4, 6):
            Kmax, h = cfg(L)
            Qmax = L * h
            k0 = [mp.mpf(j) / (L + 1) * Kmax for j in range(1, L + 1)]
            qs = [mp.mpf(i) * h for i in range(1, L + 1)]
            J = mp.matrix(L, L)
            for i in range(L):
                D = mp.fsum(mp.exp(qs[i] * k0[j]) for j in range(L))
                for j in range(L):
                    J[i, j] = qs[i] * mp.exp(qs[i] * k0[j]) / D
            Jinv = J ** (-1)
            # Verify inversion accuracy at 50-digit precision
            prod = J * Jinv
            inv_err = max(abs(prod[i, j] - (1 if i == j else 0)) for i in range(L) for j in range(L))
            assert inv_err < mp.mpf("1e-40"), f"High-precision inverse check failed: {inv_err}"

            norm_inf = max(mp.fsum(abs(Jinv[i, j]) for j in range(L)) for i in range(L))
            mu = 1 / norm_inf
            a_geom = min(k0[0], Kmax - k0[-1], min((k0[j + 1] - k0[j]) / 2 for j in range(L - 1)))
            a_quad = 2 * mu / (Qmax ** 2)
            assert a_quad < a_geom, f"Expected quadratic constraint to bind at L={L}, regime={regime_id}"
            a_max = a_quad
            # At a = 2*mu/Qmax^2, (2*a*mu - 0.5*Qmax^2*a^2)/4 = mu^2 / (2*Qmax^2)
            arg = (2 * a_max * mu - mp.mpf("0.5") * (Qmax ** 2) * (a_max ** 2)) / 4
            arg_exact = (mu ** 2) / (2 * (Qmax ** 2))
            assert abs(arg - arg_exact) < mp.mpf("1e-45")
            eps_hm_over_M = mp.tanh(arg)
            eps_phys_over_M = (mp.mpf(8) / 9) * eps_hm_over_M
            H_star = int(mp.ceil(L * mp.exp(Qmax * Kmax)))
            rows.append({
                "regime": regime_id,
                "L": L,
                "K_max": float(Kmax),
                "Q_max": float(Qmax),
                "h": float(h),
                "rho": float(Qmax * Kmax),
                "mu": float(mu),
                "a_geom": float(a_geom),
                "a_max": float(a_max),
                "eps_hm_over_M": float(eps_hm_over_M),
                "eps_phys_over_M": float(eps_phys_over_M),
                "H_star": H_star,
            })

    with open(DATA_DIR / "conditioning_examples.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    return rows, {
        "key_spacing": "k_j^0 = j/(L+1) * K_max",
        "L_values": [2, 3, 4, 6],
        "rows": rows,
    }


def write_tikz_figure(rows_a, sum_a, rows_b, sum_b, rows_c, sum_c):
    """Write a crisp 3-panel pure TikZ vector graphic matching PIEQ styling."""
    # Coordinate mapping helpers (each panel plot box: width W=4.35cm, height H=3.30cm)
    W, H = 4.35, 3.25
    GAP = 1.65  # horizontal gap between panels

    # --- Panel A mapping: x in [0, 20], y in [0, 1.20] ---
    def ax_a(t):
        return (t / 20.0) * W

    def ay_a(val):
        return (val / 1.20) * H

    # Sample clean polyline for Panel A
    pts_a = " -- ".join(f"({ax_a(r['t']):.3f},{ay_a(r['discrepancy_over_M']):.3f})" for r in rows_a[::2] + [rows_a[-1]])
    t_star = sum_a["t_star"]
    y_star = sum_a["peak_relaxed_over_M"]
    n_ceil = sum_a["n_ceil"]
    y_ceil = sum_a["peak_ceil_over_M"]
    y_89 = (8.0 / 9.0) * y_star

    # --- Panel B mapping: x in [0.2, 12.0], log10(y) in [-6.0, 0.0] ---
    x0_b = W + GAP

    def ax_b(kap):
        return x0_b + ((kap - 0.2) / (12.0 - 0.2)) * W

    def ay_b(val):
        lv = max(-6.0, min(0.0, math.log10(max(val, 1e-12))))
        return ((lv - (-6.0)) / 6.0) * H

    # Filter rows inside [0.2, 12.0]
    pts_b_minus = " -- ".join(f"({ax_b(r['kappa']):.3f},{ay_b(r['eps_minus']):.3f})" for r in rows_b[::2] + [rows_b[-1]])
    pts_b_plus = " -- ".join(f"({ax_b(r['kappa']):.3f},{ay_b(r['eps_plus']):.3f})" for r in rows_b[::2] + [rows_b[-1]])

    # Asymptotic curves only where <= 0.95
    rows_b_asym_m = [r for r in rows_b if r["eps_minus_asym"] <= 0.95]
    rows_b_asym_p = [r for r in rows_b if r["eps_plus_asym"] <= 0.95]
    pts_b_minus_asym = " -- ".join(f"({ax_b(r['kappa']):.3f},{ay_b(r['eps_minus_asym']):.3f})" for r in rows_b_asym_m[::2])
    pts_b_plus_asym = " -- ".join(f"({ax_b(r['kappa']):.3f},{ay_b(r['eps_plus_asym']):.3f})" for r in rows_b_asym_p[::2])

    # Shaded nonvacuous gap polygon where eps_plus < eps_minus (kappa <= kappa_cross)
    k_cross = sum_b["kappa_cross_observed"]
    rows_b_gap = [r for r in rows_b if r["kappa"] <= k_cross]
    y_cross = sum_b["eps_cross_observed"]
    poly_top = [f"({ax_b(r['kappa']):.3f},{ay_b(r['eps_minus']):.3f})" for r in rows_b_gap[::2]]
    poly_top.append(f"({ax_b(k_cross):.3f},{ay_b(y_cross):.3f})")
    poly_bot = [f"({ax_b(r['kappa']):.3f},{ay_b(r['eps_plus']):.3f})" for r in reversed(rows_b_gap[::2])]
    gap_poly = " -- ".join(poly_top + poly_bot) + " -- cycle"

    # --- Panel C mapping: B in [1, 32], G_C in [0, 8.8] ---
    x0_c = 2.0 * (W + GAP)

    def ax_c(B):
        return x0_c + ((B - 1.0) / 31.0) * W

    def ay_c(g):
        return (g / 8.8) * H

    pts_c1 = " -- ".join(f"({ax_c(r['B']):.3f},{ay_c(r['G_C_ratio_1']):.3f})" for r in rows_c)
    pts_c3 = " -- ".join(f"({ax_c(r['B']):.3f},{ay_c(r['G_C_ratio_3']):.3f})" for r in rows_c)
    pts_c7 = " -- ".join(f"({ax_c(r['B']):.3f},{ay_c(r['G_C_ratio_7']):.3f})" for r in rows_c)

    tex = f"""% Auto-generated by scripts/generate_validation_figures.py — do not edit manually.
\\begin{{tikzpicture}}[x=1cm,y=1cm,font=\\scriptsize\\sffamily]
  % ==================== PANEL A: Hidden Historical Mass ====================
  \\begin{{scope}}
    % Grid
    \\foreach \\yt/\\yl in {{0.0/0, 0.3/0.3, 0.6/0.6, 0.9/0.9, 1.2/1.2}} {{
      \\draw[black!10,very thin] (0,{{(\\yt/1.20)*{H:.3f}}}) -- ({W:.3f},{{(\\yt/1.20)*{H:.3f}}});
      \\draw[primary!70,thin] (-0.07,{{(\\yt/1.20)*{H:.3f}}}) -- (0,{{(\\yt/1.20)*{H:.3f}}});
      \\node[left,font=\\tiny\\sffamily] at (-0.08,{{(\\yt/1.20)*{H:.3f}}}) {{\\yl}};
    }}
    \\foreach \\xt in {{0, 5, 10, 15, 20}} {{
      \\draw[black!10,very thin] ({{(\\xt/20.0)*{W:.3f}}},0) -- ({{(\\xt/20.0)*{W:.3f}}},{H:.3f});
      \\draw[primary!70,thin] ({{(\\xt/20.0)*{W:.3f}}},-0.07) -- ({{(\\xt/20.0)*{W:.3f}}},0);
      \\node[below,font=\\tiny\\sffamily] at ({{(\\xt/20.0)*{W:.3f}}},-0.08) {{\\xt}};
    }}
    % Axes box
    \\draw[primary,semithick] (0,0) rectangle ({W:.3f},{H:.3f});

    % 8/9 physical guarantee threshold
    \\draw[alert!80,densely dashed,semithick] (0,{ay_a(y_89):.3f}) -- ({W:.3f},{ay_a(y_89):.3f});
    \\node[anchor=north east,font=\\tiny\\sffamily,color=alert,fill=white,inner sep=1pt] at ({W-0.06:.3f},{ay_a(y_89)-0.04:.3f}) {{$\\tfrac{{8}}{{9}} d_{{\\mathrm{{app}}}} = {y_89:.3f}M$}};

    % Curve
    \\draw[accent,very thick] {pts_a};

    % Key points: t=0, t*=sqrt(10), n=ceil(t*)=4
    \\draw[primary!60,densely dotted] ({ax_a(t_star):.3f},0) -- ({ax_a(t_star):.3f},{ay_a(y_star):.3f});
    \\fill[primary] (0,0) circle (1.5pt);
    \\fill[accent] ({ax_a(t_star):.3f},{ay_a(y_star):.3f}) circle (1.9pt);
    \\fill[alert] ({ax_a(n_ceil):.3f},{ay_a(y_ceil):.3f}) circle (1.8pt);

    % Annotations
    \\node[anchor=south west,font=\\tiny\\sffamily,color=accent,inner sep=1pt] at ({ax_a(t_star)+0.06:.3f},{ay_a(y_star)+0.08:.3f}) {{$t^*\\!=\\!\\sqrt{{10}}$ (${y_star:.3f}M$)}};
    \\node[anchor=west,font=\\tiny\\sffamily,color=alert,fill=white,inner sep=1pt] at ({ax_a(n_ceil)+0.16:.3f},{ay_a(y_ceil)-1.25:.3f}) {{$\\lceil t^*\\rceil\\!=\\!4$ (${y_ceil:.3f}M$)}};
    \\draw[alert,thin,-{{Stealth[length=1.2mm]}}] ({ax_a(n_ceil)+0.42:.3f},{ay_a(y_ceil)-1.12:.3f}) -- ({ax_a(n_ceil)+0.03:.3f},{ay_a(y_ceil)-0.06:.3f});
    \\node[anchor=south west,font=\\tiny\\sffamily,color=primary] at (0.14,0.06) {{$t\\!=\\!0$: $0$ current err.}};

    % Titles / labels
    \\node[above,font=\\scriptsize\\bfseries\\sffamily,color=primary] at ({W/2:.3f},{H+0.08:.3f}) {{(a) Hidden Historical Mass ($D\\!=\\!1,\\,\\hat D\\!=\\!10$)}};
    \\node[below,font=\\tiny\\sffamily] at ({W/2:.3f},-0.34) {{Appended suffix mass $t$ ($g=-M$)}};
    \\node[rotate=90,above,font=\\tiny\\sffamily] at (-0.48,{H/2:.3f}) {{Output gap / $M$}};
  \\end{{scope}}

  % ==================== PANEL B: Collective Spectral Separation ====================
  \\begin{{scope}}
    % Grid
    \\foreach \\lv/\\yl in {{-6/10^{{-6}}, -4/10^{{-4}}, -2/10^{{-2}}, 0/10^{{0}}}} {{
      \\draw[black!10,very thin] ({x0_b:.3f},{{((\\lv+6.0)/6.0)*{H:.3f}}}) -- ({x0_b+W:.3f},{{((\\lv+6.0)/6.0)*{H:.3f}}});
      \\draw[primary!70,thin] ({x0_b-0.07:.3f},{{((\\lv+6.0)/6.0)*{H:.3f}}}) -- ({x0_b:.3f},{{((\\lv+6.0)/6.0)*{H:.3f}}});
      \\node[left,font=\\tiny\\sffamily] at ({x0_b-0.07:.3f},{{((\\lv+6.0)/6.0)*{H:.3f}}}) {{$\\yl$}};
    }}
    \\foreach \\xk in {{2, 4, 6, 8, 10, 12}} {{
      \\draw[black!10,very thin] ({{{x0_b:.3f}+((\\xk-0.2)/11.8)*{W:.3f}}},0) -- ({{{x0_b:.3f}+((\\xk-0.2)/11.8)*{W:.3f}}},{H:.3f});
      \\draw[primary!70,thin] ({{{x0_b:.3f}+((\\xk-0.2)/11.8)*{W:.3f}}},-0.07) -- ({{{x0_b:.3f}+((\\xk-0.2)/11.8)*{W:.3f}}},0);
      \\node[below,font=\\tiny\\sffamily] at ({{{x0_b:.3f}+((\\xk-0.2)/11.8)*{W:.3f}}},-0.08) {{\\xk}};
    }}

    % Shaded separation interval eps_+ < eps_-
    \\fill[accent!14] {gap_poly};

    % Exact curves and small-kappa asymptotics
    \\draw[accent!65,densely dashed,semithick] {pts_b_minus_asym};
    \\draw[alert!65,densely dashed,semithick] {pts_b_plus_asym};
    \\draw[accent,very thick] {pts_b_minus};
    \\draw[alert,very thick] {pts_b_plus};

    % Crossing marker
    \\draw[primary!65,densely dotted] ({ax_b(k_cross):.3f},0) -- ({ax_b(k_cross):.3f},{ay_b(y_cross):.3f});
    \\fill[primary] ({ax_b(k_cross):.3f},{ay_b(y_cross):.3f}) circle (1.7pt);
    \\node[anchor=north west,font=\\tiny\\sffamily,color=primary,inner sep=1pt] at ({ax_b(k_cross)+0.06:.3f},{ay_b(0.05):.3f}) {{$\\kappa_\\times\\!\\approx\\!{k_cross:.2f}$}};

    % Axes box
    \\draw[primary,semithick] ({x0_b:.3f},0) rectangle ({x0_b+W:.3f},{H:.3f});

    % Direct curve labels & shaded region label
    \\node[anchor=south,font=\\tiny\\sffamily,color=accent,inner sep=1pt] at ({ax_b(6.25):.3f},{ay_b(0.178)+0.025:.3f}) {{$\\varepsilon_-(\\kappa)$}};
    \\node[anchor=north west,font=\\tiny\\sffamily,color=alert,inner sep=1pt] at ({ax_b(3.75):.3f},{ay_b(0.048):.3f}) {{$\\varepsilon_+(\\kappa)$}};
    \\node[anchor=center,font=\\tiny\\sffamily,color=accent!85!black,align=center,inner sep=0.5pt] at ({ax_b(1.25):.3f},{ay_b(0.0085):.3f}) {{valid\\\\[-1.5pt]gap}};
    \\node[anchor=south east,font=\\tiny\\sffamily,color=black!65] at ({x0_b+W-0.05:.3f},0.05) {{dashed: small-$\\kappa$ asymp.}};

    % Titles / labels
    \\node[above,font=\\scriptsize\\bfseries\\sffamily,color=primary] at ({x0_b+W/2:.3f},{H+0.08:.3f}) {{(b) Spectral Separation ($L\\!=\\!16$, $a\\!=\\!b\\!=\\!1$)}};
    \\node[below,font=\\tiny\\sffamily] at ({x0_b+W/2:.3f},-0.34) {{Concentration parameter $\\kappa$}};
    \\node[rotate=90,above,font=\\tiny\\sffamily] at ({x0_b-0.66:.3f},{H/2:.3f}) {{Threshold ($\\log_{{10}}$)}};
  \\end{{scope}}

  % ==================== PANEL C: Collective Compression Gain ====================
  \\begin{{scope}}
    % Grid
    \\foreach \\yg in {{0, 2, 4, 6, 8}} {{
      \\draw[black!10,very thin] ({x0_c:.3f},{{(\\yg/8.8)*{H:.3f}}}) -- ({x0_c+W:.3f},{{(\\yg/8.8)*{H:.3f}}});
      \\draw[primary!70,thin] ({x0_c-0.07:.3f},{{(\\yg/8.8)*{H:.3f}}}) -- ({x0_c:.3f},{{(\\yg/8.8)*{H:.3f}}});
      \\node[left,font=\\tiny\\sffamily] at ({x0_c-0.08:.3f},{{(\\yg/8.8)*{H:.3f}}}) {{\\yg}};
    }}
    \\foreach \\xb in {{1, 8, 16, 24, 32}} {{
      \\draw[black!10,very thin] ({{{x0_c:.3f}+((\\xb-1.0)/31.0)*{W:.3f}}},0) -- ({{{x0_c:.3f}+((\\xb-1.0)/31.0)*{W:.3f}}},{H:.3f});
      \\draw[primary!70,thin] ({{{x0_c:.3f}+((\\xb-1.0)/31.0)*{W:.3f}}},-0.07) -- ({{{x0_c:.3f}+((\\xb-1.0)/31.0)*{W:.3f}}},0);
      \\node[below,font=\\tiny\\sffamily] at ({{{x0_c:.3f}+((\\xb-1.0)/31.0)*{W:.3f}}},-0.08) {{\\xb}};
    }}

    % Saturation asymptotes 1 + s/p = 2, 4, 8
    \\draw[primary!55,densely dashed,thin] ({x0_c:.3f},{ay_c(2.0):.3f}) -- ({x0_c+W:.3f},{ay_c(2.0):.3f});
    \\draw[accent!65,densely dashed,thin] ({x0_c:.3f},{ay_c(4.0):.3f}) -- ({x0_c+W:.3f},{ay_c(4.0):.3f});
    \\draw[alert!65,densely dashed,thin] ({x0_c:.3f},{ay_c(8.0):.3f}) -- ({x0_c+W:.3f},{ay_c(8.0):.3f});

    % Curves
    \\draw[primary,thick] {pts_c1};
    \\draw[accent,very thick] {pts_c3};
    \\draw[alert,very thick] {pts_c7};

    % Axes box
    \\draw[primary,semithick] ({x0_c:.3f},0) rectangle ({x0_c+W:.3f},{H:.3f});

    % Direct labels
    \\node[anchor=south east,font=\\tiny\\sffamily,color=alert,inner sep=1pt] at ({x0_c+W-0.06:.3f},{ay_c(8.0)+0.03:.3f}) {{$s/p\\!=\\!7\\;(\\to 8)$}};
    \\node[anchor=south east,font=\\tiny\\sffamily,color=accent,inner sep=1pt] at ({x0_c+W-0.06:.3f},{ay_c(4.0)+0.03:.3f}) {{$s/p\\!=\\!3\\;(\\to 4)$}};
    \\node[anchor=south east,font=\\tiny\\sffamily,color=primary,inner sep=1pt] at ({x0_c+W-0.06:.3f},{ay_c(2.0)+0.03:.3f}) {{$s/p\\!=\\!1\\;(\\to 2)$}};

    % Titles / labels
    \\node[above,font=\\scriptsize\\bfseries\\sffamily,color=primary] at ({x0_c+W/2:.3f},{H+0.08:.3f}) {{(c) Collective Scaling $G_C(B)$}};
    \\node[below,font=\\tiny\\sffamily] at ({x0_c+W/2:.3f},-0.34) {{Number of sessions $B$}};
    \\node[rotate=90,above,font=\\tiny\\sffamily] at ({x0_c-0.38:.3f},{H/2:.3f}) {{Gain $G_C = R_{{\\mathrm{{ind}}}}/R_{{\\mathrm{{joint}}}}$}};
  \\end{{scope}}
\\end{{tikzpicture}}
"""
    (FIG_DIR / "validation_panels.tex").write_text(tex)


def main():
    rows_a, sum_a = generate_panel_a()
    rows_b, sum_b = generate_panel_b()
    rows_c, sum_c = generate_panel_c()
    _, sum_cond = generate_conditioning_examples()
    write_tikz_figure(rows_a, sum_a, rows_b, sum_b, rows_c, sum_c)

    summary = {
        "panel_a": sum_a,
        "panel_b": sum_b,
        "panel_c": sum_c,
        "conditioning_examples": sum_cond,
    }
    (DATA_DIR / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
