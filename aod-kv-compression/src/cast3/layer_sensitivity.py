"""Workstream H: Layer-Specific Attention Perturbation & Error Allocation Suite (Theorem 3).

Measures controlled layer-specific attention perturbations Delta O_l injected directly into
layer l's pre-o_proj attention output, quantifying:
  1. Downstream final-logit distortions ||Delta z||_inf, ||Delta z||_2,
  2. Downstream next-token KL divergence and greedy-margin violation rate,
  3. Empirical local sensitivity weights w_hat_l = E[||Delta z||_inf / eps_l] (explicitly
     contrasted with worst-case weight-norm Lipschitz upper bounds—never assuming early
     layers always require tighter tolerances!),
  4. Closed-loop downstream KV perturbation cascade ||Delta K_r||_2, ||Delta V_r||_2 for r > l,
  5. Optimal per-layer KV budget allocation solving min sum_l b_l s.t. sum_l w_l eps_l(b_l) <= eps_model.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn.functional as F


def measure_layer_sensitivities(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    layers: Optional[Sequence[int]] = None,
    epsilons: Optional[Sequence[float]] = None,
    n_directions: int = 8,
    eval_last_k_tokens: int = 32,
    seed: int = 20261207,
    include_structured_direction: bool = True,
) -> dict[str, Any]:
    """Inject controlled Euclidean-norm perturbations eps into each layer's pre-o_proj output.

    Pass 2 Scientific Audit Controls (never attribute numerical floors to BF16 without isolating causes!):
      1. `repeated_clean_control`: runs the exact clean forward pass TWICE before hooking,
         measuring pure kernel/run-to-run non-determinism.
      2. `zero_perturbation_control` (eps = 0.0 per layer): registers the exact pre-o_proj hook
         and adds an all-zero tensor `torch.zeros_like(x)`, isolating hook/clone/kernel-dispatch
         effects from nonzero perturbations.
      3. Multiple perturbation directions (`n_directions` isotropic unit vectors + optional
         attention-aligned structured direction parallel to `x` itself).
      4. Auto-selects compression-scale epsilons (0.10, 0.25, 0.50, 1.00) in bf16/fp16 (and allows
         explicit custom sweeps including sub-ULP regimes for cross-precision comparison).
    """
    device = input_ids.device
    n_layers = int(model.config.num_hidden_layers)
    layer_list = list(range(n_layers)) if layers is None else [int(x) for x in layers]
    seq_len = int(input_ids.shape[1])
    k_eval = min(eval_last_k_tokens, seq_len)
    model_dtype = next(model.parameters()).dtype
    if epsilons is None:
        epsilons = (0.10, 0.25, 0.50, 1.00) if model_dtype in (torch.bfloat16, torch.float16) else (1e-3, 1e-2, 5e-2, 0.25)

    # 1. Clean reference forward pass #1: capture clean logits and clean downstream K_r, V_r
    clean_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    kv_hooks = []
    for l_idx in range(n_layers):
        attn = model.model.layers[l_idx].self_attn

        def make_kv_hook(idx: int):
            def kh(_m, _i, out):
                clean_kv[idx] = (out.detach()[:, -k_eval:, :].float().cpu(), clean_kv.get(idx, (None, None))[1])
            def vh(_m, _i, out):
                clean_kv[idx] = (clean_kv.get(idx, (None, None))[0], out.detach()[:, -k_eval:, :].float().cpu())
            return kh, vh

        kh, vh = make_kv_hook(l_idx)
        kv_hooks.append(attn.k_proj.register_forward_hook(kh))
        kv_hooks.append(attn.v_proj.register_forward_hook(vh))

    with torch.no_grad():
        clean_out = model(input_ids=input_ids, use_cache=False)
    for h in kv_hooks:
        h.remove()

    z_clean = clean_out.logits[0, -k_eval:, :].detach().float().cpu()  # [k_eval, V]

    # 1b. Repeated clean reference execution #2 (NO hooks — isolates pure non-determinism!)
    with torch.no_grad():
        clean_out_rep = model(input_ids=input_ids, use_cache=False)
    z_clean_rep = clean_out_rep.logits[0, -k_eval:, :].detach().float().cpu()
    rep_dz = z_clean_rep - z_clean
    repeated_clean_control = {
        "logit_linf_mean": round(float(torch.max(torch.abs(rep_dz), dim=-1).values.mean().item()), 7),
        "logit_linf_max": round(float(torch.max(torch.abs(rep_dz)).item()), 7),
        "logit_l2_mean": round(float(torch.linalg.norm(rep_dz, dim=-1).mean().item()), 7),
        "exact_bitwise_match": bool(torch.equal(z_clean, z_clean_rep)),
    }
    log_p_clean = F.log_softmax(z_clean, dim=-1)
    p_clean = log_p_clean.exp()
    top2 = torch.topk(z_clean, k=2, dim=-1)
    greedy_clean = top2.indices[:, 0]
    margins_clean = top2.values[:, 0] - top2.values[:, 1]  # [k_eval]

    # Compute weight-matrix spectral norm diagnostic ||W_O,l||_2 (for Lipschitz contrast!)
    w_lm_inf = float(torch.linalg.norm(model.lm_head.weight.detach().float().cpu(), dim=1).max().item())

    gen = torch.Generator(device="cpu").manual_seed(seed)
    per_layer: dict[str, Any] = {}

    for l_idx in layer_list:
        attn_mod = model.model.layers[l_idx].self_attn
        w_o_spec = float(torch.linalg.matrix_norm(attn_mod.o_proj.weight.detach().float().cpu(), ord=2).item())

        # 2a. Zero-perturbation hook control (eps = 0.0: isolates hook / tensor-copy side effects!)
        def _zero_hook(_mod, inp):
            x = inp[0]
            return (x + torch.zeros_like(x),) + inp[1:]

        zh = attn_mod.o_proj.register_forward_pre_hook(_zero_hook)
        with torch.no_grad():
            z0_out = model(input_ids=input_ids, use_cache=False)
        zh.remove()
        z0 = z0_out.logits[0, -k_eval:, :].detach().float().cpu()
        dz0 = z0 - z_clean
        zero_ctrl = {
            "logit_linf_mean": round(float(torch.max(torch.abs(dz0), dim=-1).values.mean().item()), 7),
            "logit_linf_max": round(float(torch.max(torch.abs(dz0)).item()), 7),
            "exact_bitwise_match": bool(torch.equal(z_clean, z0)),
        }

        eps_reports = []
        w_hat_linf_samples = []
        w_hat_l2_samples = []

        for eps in epsilons:
            linf_list, l2_list, kl_list, margin_viol_list, greedy_flip_list = [], [], [], [], []
            downstream_dk_list, downstream_dv_list = [], []
            structured_linf_list = []

            total_dirs = n_directions + (1 if include_structured_direction else 0)
            for dir_idx in range(total_dirs):
                is_struct = include_structured_direction and (dir_idx == n_directions)

                # Hook pre-o_proj at layer l_idx to inject exact norm-eps perturbation on eval slice
                def make_inject_hook(eps_val: float, structured: bool):
                    def pre_hook(_mod, inp):
                        x = inp[0]
                        if structured:
                            # Structured direction aligned with actual attention output x (models scaling/mass drift!)
                            x_f = x.detach().float()
                            norms = torch.linalg.norm(x_f, dim=-1, keepdim=True).clamp_min(1e-12)
                            delta = (x_f / norms) * eps_val
                        else:
                            noise = torch.randn(x.shape, generator=gen, dtype=torch.float32)
                            norms = torch.linalg.norm(noise, dim=-1, keepdim=True).clamp_min(1e-12)
                            delta = (noise / norms) * eps_val
                        x_pert = x + delta.to(device=x.device, dtype=x.dtype)
                        return (x_pert,) + inp[1:]
                    return pre_hook

                # Also capture downstream K, V at layer l_idx + 1 (if exists) and final layer L - 1
                probe_layers = sorted({r for r in (l_idx + 1, n_layers - 1) if r > l_idx and r < n_layers})
                pert_kv: dict[int, list[Optional[torch.Tensor]]] = {r: [None, None] for r in probe_layers}
                p_hooks = [attn_mod.o_proj.register_forward_pre_hook(make_inject_hook(float(eps), is_struct))]
                for r in probe_layers:
                    r_attn = model.model.layers[r].self_attn

                    def make_pkv(r_id: int):
                        def pk(_m, _i, o):
                            pert_kv[r_id][0] = o.detach()[:, -k_eval:, :].float().cpu()
                        def pv(_m, _i, o):
                            pert_kv[r_id][1] = o.detach()[:, -k_eval:, :].float().cpu()
                        return pk, pv

                    pk, pv = make_pkv(r)
                    p_hooks.append(r_attn.k_proj.register_forward_hook(pk))
                    p_hooks.append(r_attn.v_proj.register_forward_hook(pv))

                with torch.no_grad():
                    p_out = model(input_ids=input_ids, use_cache=False)
                for h in p_hooks:
                    h.remove()

                z_pert = p_out.logits[0, -k_eval:, :].detach().float().cpu()
                dz = z_pert - z_clean
                dz_linf = torch.max(torch.abs(dz), dim=-1).values
                dz_l2 = torch.linalg.norm(dz, dim=-1)
                log_p_pert = F.log_softmax(z_pert, dim=-1)
                kl = torch.sum(p_clean * (log_p_clean - log_p_pert), dim=-1)
                flips = (torch.argmax(z_pert, dim=-1) != greedy_clean).float()
                cert_viol = (dz_linf >= 0.5 * margins_clean).float()

                if is_struct:
                    structured_linf_list.append(float(dz_linf.mean().item()))
                else:
                    linf_list.append(float(dz_linf.mean().item()))
                    l2_list.append(float(dz_l2.mean().item()))
                    kl_list.append(float(kl.mean().item()))
                    greedy_flip_list.append(float(flips.mean().item()))
                    margin_viol_list.append(float(cert_viol.mean().item()))

                    if eps <= min(epsilons) * 1.5:
                        w_hat_linf_samples.append(float(dz_linf.mean().item()) / float(eps))
                        w_hat_l2_samples.append(float(dz_l2.mean().item()) / float(eps))

                # Measure downstream KV cascade norm (average over probe layers r > l)
                if probe_layers and not is_struct:
                    dks, dvs = [], []
                    for r in probe_layers:
                        ck, cv = clean_kv[r]
                        pk_t, pv_t = pert_kv[r]
                        if pk_t is not None and ck is not None:
                            dks.append(float(torch.linalg.norm(pk_t - ck, dim=-1).mean().item()) / float(eps))
                        if pv_t is not None and cv is not None:
                            dvs.append(float(torch.linalg.norm(pv_t - cv, dim=-1).mean().item()) / float(eps))
                    if dks:
                        downstream_dk_list.append(float(np.mean(dks)))
                    if dvs:
                        downstream_dv_list.append(float(np.mean(dvs)))

            eps_reports.append({
                "eps": float(eps),
                "logit_linf_mean": round(float(np.mean(linf_list)), 6),
                "logit_linf_std": round(float(np.std(linf_list)), 6),
                "logit_linf_structured_dir": round(float(np.mean(structured_linf_list)), 6) if structured_linf_list else None,
                "logit_l2_mean": round(float(np.mean(l2_list)), 6),
                "kl_mean": round(float(np.mean(kl_list)), 7),
                "greedy_flip_rate": round(float(np.mean(greedy_flip_list)), 5),
                "per_step_margin_cert_violation_rate": round(float(np.mean(margin_viol_list)), 5),
                "downstream_dK_per_eps": round(float(np.mean(downstream_dk_list)) if downstream_dk_list else 0.0, 4),
                "downstream_dV_per_eps": round(float(np.mean(downstream_dv_list)) if downstream_dv_list else 0.0, 4),
            })

        # Estimate local sensitivity via OLS linear slope across eps_sweep (robust to bf16 ULP floor!)
        eps_arr = np.array([e["eps"] for e in eps_reports], dtype=np.float64)
        linf_arr = np.array([e["logit_linf_mean"] for e in eps_reports], dtype=np.float64)
        l2_arr = np.array([e["logit_l2_mean"] for e in eps_reports], dtype=np.float64)
        if eps_arr.size >= 2 and np.std(eps_arr) > 1e-12:
            slope_inf, intercept_inf = np.polyfit(eps_arr, linf_arr, 1)
            slope_l2, _ = np.polyfit(eps_arr, l2_arr, 1)
            pred_inf = slope_inf * eps_arr + intercept_inf
            ss_res = float(np.sum((linf_arr - pred_inf) ** 2))
            ss_tot = float(np.sum((linf_arr - np.mean(linf_arr)) ** 2))
            r2_inf = 1.0 - ss_res / max(ss_tot, 1e-15) if ss_tot > 1e-15 else 0.0
        else:
            slope_inf = float(np.mean(w_hat_linf_samples))
            slope_l2 = float(np.mean(w_hat_l2_samples))
            intercept_inf = 0.0
            r2_inf = float("nan")

        per_layer[f"layer_{l_idx}"] = {
            "layer_idx": l_idx,
            "zero_perturbation_control": zero_ctrl,
            "empirical_w_linf": round(float(max(0.0, slope_inf)), 5),
            "empirical_w_l2": round(float(max(0.0, slope_l2)), 5),
            "empirical_w_linf_min_eps_ratio": round(float(np.mean(w_hat_linf_samples)), 5),
            "ulp_intercept_linf": round(float(intercept_inf), 5),
            "linearity_r2": round(float(r2_inf), 4) if np.isfinite(r2_inf) else None,
            "w_o_spectral_norm": round(w_o_spec, 4),
            "eps_sweep": eps_reports,
        }

    # Check monotonicity empirically (does layer 0 always have highest sensitivity?)
    ordered_w = [(per_layer[f"layer_{l}"]["layer_idx"], per_layer[f"layer_{l}"]["empirical_w_linf"]) for l in layer_list]
    peak_layer = max(ordered_w, key=lambda x: x[1])[0]

    return {
        "seq_len": seq_len,
        "dtype": str(model_dtype),
        "device": str(device),
        "n_directions": n_directions,
        "eval_last_k_tokens": k_eval,
        "repeated_clean_control": repeated_clean_control,
        "clean_greedy_margin_p10": round(float(torch.quantile(margins_clean, 0.10).item()), 5),
        "clean_greedy_margin_p50": round(float(torch.quantile(margins_clean, 0.50).item()), 5),
        "clean_greedy_margin_min": round(float(margins_clean.min().item()), 5),
        "lm_head_max_row_l2_norm": round(w_lm_inf, 4),
        "most_sensitive_layer": int(peak_layer),
        "early_layer_most_sensitive": bool(peak_layer == layer_list[0]),
        "per_layer": per_layer,
        "note": (
            "empirical_w_linf is a local finite-perturbation OLS sensitivity estimate, NOT a certified "
            "global Lipschitz constant. Repeated-clean and eps=0 hook controls isolate non-determinism "
            "and hook side-effects from precision/ULP effects."
        ),
    }


def solve_layer_error_allocation(
    weights: dict[int, float],
    rate_distortion: dict[int, list[tuple[float, float]]],
    eps_model: float,
) -> dict[str, Any]:
    """Discrete greedy marginal-utility allocator for min sum_l b_l s.t. sum_l w_l * eps_l(b_l) <= eps_model.

    Args:
        weights: {layer_idx: w_l > 0}
        rate_distortion: {layer_idx: [(budget_frac, eps_l), ...]} sorted ascending by budget_frac.
        eps_model: target total weighted error budget.

    Returns optimal per-layer budget assignment and comparison against uniform budget allocation.
    """
    layers = sorted(weights.keys())
    # Ensure each layer's RD table is sorted ascending in budget and monotone non-increasing in error
    rd_sorted: dict[int, list[tuple[float, float]]] = {}
    for l in layers:
        pts = sorted(rate_distortion[l], key=lambda x: x[0])
        rd_sorted[l] = pts

    # Start every layer at minimum budget index 0
    idx = {l: 0 for l in layers}

    def total_weighted_err() -> float:
        return sum(weights[l] * rd_sorted[l][idx[l]][1] for l in layers)

    def total_budget() -> float:
        return sum(rd_sorted[l][idx[l]][0] for l in layers)

    # Greedily upgrade the layer offering largest weighted error reduction per unit byte increase
    while total_weighted_err() > eps_model:
        best_l = None
        best_gain = -1.0
        for l in layers:
            if idx[l] + 1 >= len(rd_sorted[l]):
                continue
            b0, e0 = rd_sorted[l][idx[l]]
            b1, e1 = rd_sorted[l][idx[l] + 1]
            db = max(b1 - b0, 1e-9)
            gain = weights[l] * max(0.0, e0 - e1) / db
            if gain > best_gain:
                best_gain = gain
                best_l = l
        if best_l is None or best_gain <= 0.0:
            break
        idx[best_l] += 1

    alloc = {l: {"budget_frac": rd_sorted[l][idx[l]][0], "eps": rd_sorted[l][idx[l]][1]} for l in layers}
    opt_mean_budget = total_budget() / max(len(layers), 1)
    opt_err = total_weighted_err()

    # Compare against minimum UNIFORM budget achieving <= eps_model
    n_grid = min(len(rd_sorted[l]) for l in layers)
    unif_budget = 1.0
    unif_err = float("inf")
    for gi in range(n_grid):
        e_u = sum(weights[l] * rd_sorted[l][gi][1] for l in layers)
        b_u = float(np.mean([rd_sorted[l][gi][0] for l in layers]))
        if e_u <= eps_model:
            unif_budget = b_u
            unif_err = e_u
            break

    return {
        "eps_model_target": eps_model,
        "feasible": bool(opt_err <= eps_model + 1e-12),
        "achieved_weighted_error": round(opt_err, 6),
        "adaptive_mean_budget": round(opt_mean_budget, 4),
        "uniform_mean_budget_for_same_target": round(unif_budget, 4),
        "memory_savings_ratio": round(1.0 - opt_mean_budget / max(unif_budget, 1e-9), 4),
        "per_layer_allocation": alloc,
    }


def run_layer_sensitivity_self_test() -> dict[str, Any]:
    """Fast (<1s) CPU verification of Workstream H sensitivity measurement and budget allocator."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(11)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    inp = torch.randint(0, 256, (1, 32))
    sens = measure_layer_sensitivities(model, inp, epsilons=(1e-3, 1e-2), n_directions=3, eval_last_k_tokens=16)

    # Test heterogeneous rate-distortion allocation
    weights = {l: sens["per_layer"][f"layer_{l}"]["empirical_w_linf"] for l in range(4)}
    rd = {
        0: [(0.10, 0.40), (0.20, 0.20), (0.35, 0.10), (0.50, 0.05), (1.00, 0.0)],
        1: [(0.10, 0.05), (0.20, 0.03), (0.35, 0.02), (0.50, 0.01), (1.00, 0.0)],
        2: [(0.10, 0.60), (0.20, 0.30), (0.35, 0.12), (0.50, 0.04), (1.00, 0.0)],
        3: [(0.10, 0.10), (0.20, 0.06), (0.35, 0.03), (0.50, 0.01), (1.00, 0.0)],
    }
    target_eps = 0.25 * sum(weights[l] * rd[l][0][1] for l in range(4))
    alloc = solve_layer_error_allocation(weights, rd, eps_model=target_eps)
    assert alloc["feasible"]
    assert alloc["adaptive_mean_budget"] <= alloc["uniform_mean_budget_for_same_target"] + 1e-9

    return {
        "dummy_sensitivity": sens,
        "allocator_check": alloc,
        "status": "ALL_WORKSTREAM_H_SELF_TESTS_PASSED",
    }
