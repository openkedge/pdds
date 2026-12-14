"""Generate the appendix tables from immutable archived records and checked paired statistics."""
from pathlib import Path
from statistics import mean
import json

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "output/pass3"
OUT = ROOT / "output/pub2/tables"
OUT.mkdir(exist_ok=True, parents=True)


def read(path):
    return json.loads(path.read_text())


audit = read(P / "pub1_comprehensive_audit.json")
runs = list(audit["per_run_12test_and_global_72test_stats"])
assert runs == [f"{model}_{n}k" for model in ("qwen7b", "llama8b") for n in (4, 8, 32)]
files = [k.split("_")[0] + "_" + str(int(k.split("_")[1][:-1]) * 1024) for k in runs]
labels = [("Qwen" if i < 3 else "Llama") + " " + k.split("_")[1].upper() for i,k in enumerate(runs)]
names = {
    "full_kv":"Full cache", "uniform_2bit":"Uniform 2/2", "uniform_k4v2":"Uniform 4/2",
    "uniform_4bit":"Uniform 4/4", "uniform_4bit_prot":"Protected 4/4",
    "alloc_current_output_error":"Current error", "alloc_cast_dH_256":"Online AOD",
    "alloc_cast_offline_plus_online_prot":"Offline-guided", "alloc_cast_contrib_weighted":"Contribution",
    "alloc_cast_offline_cached":"Fixed positions", "ratequant_waterfilling":"Rate-based",
    "kvtuner_layerwise":"Layerwise", "alloc_cast_online_vectorized":"Online AOD",
    "fact_out_prot_out_err":"Current, error priority", "fact_cast_full_safecal":"AOD, calibrated",
    "fact_cast_no_depth_w":"AOD, flat weights"
}
current, aod, off, score = list(names)[5:9]


def row(*args):
    return " & ".join(map(str,args)) + r" \\"


def emit(name, rows):
    (OUT / (name + ".tex")).write_text("\n".join(rows) + "\n")


def pv(x):
    x = float(x)
    assert 0 < x <= 1
    if x < .001:
        m,e = f"{x:.2e}".split("e")
        return "$" + m + r"\,10^{" + str(int(e)) + "}$"
    return f"{x:.4f}".lstrip("0")


def num(x, n=5):
    return f"{x:.{n}f}".replace("-0.", "-.").removeprefix("0") if x != 0 else "0"


def ci(x,n=5):
    return "$[" + ", ".join(num(f,n) for f in x) + "]$"


def wl(d):
    assert d["ties"] == 0
    return f"{d['wins_a']}/{d['losses_a']}"


def split(name):
    return [names[p] for p in name.split(" - ")]


def delta(p):
    return f"${p:+.2f}$"


def primary():
    lines = []
    for label,d in zip(labels,audit["primary_online_6cell_gate_a"],strict=True):
        lines.append(row(label, num(d["mean_out_err"],6), num(d["mean_dH"],6),
                         delta(d["rel_mean_pct"]), "$" + num(d["abs_diff_median"],6) + "$",
                         wl(d['wins_ties_losses']), pv(d["holm_6cell_wilcoxon"]["holm_p_adj"]),
                         pv(d["holm_6cell_sign"]["holm_p_adj"])))
    emit("primary", lines)
    lines = []
    for j,(c,d) in enumerate(audit["pooled_and_clustered_comparisons"].items()):
        groups = [(" vs. ".join(split(c)), d)]
        if j == 0:
            groups.extend(zip([r"\quad Qwen",r"\quad Llama"],d["by_model"].values()))
            groups.extend(zip([r"\quad LongBench",r"\quad Synthetic"],d["by_source"].values()))
        for label,v in groups:
            cl = v["cluster_aware"]
            lines.append(row(label,delta(v["rel_mean_pct"]),ci(cl["cluster_weighted_boot_ci95"],6),
                         wl(cl["cluster_wins_ties_losses"]),pv(cl["cluster_p_wilcoxon"]),
                         pv(cl["cluster_p_sign"]),pv(cl["cluster_p_t_str"])))
        if j in (0,4):
            lines.append(r"\midrule")
    emit("pooled",lines)
    lines=[]
    for model,k in (("Qwen",runs[0]),("Llama",runs[3])):
        for name,v in zip(("Protect uniform 4/4","Contribution priority","Depth weighting","Scalar calibration"),
                          audit["factorial_4k_audit"][k].values()):
            lines.append(row(model,name,num(v["mean_a"],6),num(v["mean_b"],6),
                             delta(v["rel_mean_pct"]),ci(v["boot_ci95_obs"],6),pv(v["p_wilcoxon"])))
    emit("ablation",lines)


def tests():
    for model,indices in (("qwen",range(3)),("llama",range(3,6))):
        lines = []
        for i in indices:
            if lines:
                lines.append(r"\midrule")
            for j,v in enumerate(audit["per_run_12test_and_global_72test_stats"][runs[i]]):
                first,second = split(v["comparison"])
                if j % 4 == 0 and j:
                    lines.append(r"\addlinespace[2pt]")
                lines.append(row(labels[i].split()[-1] if not j else "", first if j%4==0 else "",second,
                    ci(v["boot_ci95_obs"]),pv(v["p_t"]),pv(v["p_sign"]),pv(v["p_wilcoxon"]),
                    pv(v["holm_within_run_12_wilcoxon"]["holm_p_adj"]),
                    pv(v["holm_global_72_wilcoxon"]["holm_p_adj"])))
        emit("tests_"+model,lines)


def live():
    def get(tag, b):
        return read(P / f"p5_quality_{tag}_b{b}.json")["per_prompt"]
    allruns = [get(f,25) for f in files] + [get(files[i],20) for i in (0,3)]
    methods = list(names)[:12]
    for j,metric in enumerate(("next_token_kl","bytes","tf_greedy_agree","em","f1","perplexity","preserve")):
        lines = []
        for name in methods:
            vs=[]
            for ps in allruns:
                pairs=[(r["policies"][name],r["policies"]["full_kv"]) for r in ps]
                if metric=="bytes":
                    val=100*mean(v["physical_persistent_bytes"]/r["physical_persistent_bytes"] for v,r in pairs)
                elif metric=="preserve":
                    val=mean(v["em"] for v,r in pairs if r["em"])
                else:
                    val=mean(v[metric] for v,r in pairs)
                vs.append(num(val,[6,2,3,3,3,2,3][j]))
            lines.append(row(names[name],*vs))
        emit(metric,lines)
    lines=[]
    for name in ["full_kv","uniform_k4v2","kvtuner_layerwise","ratequant_waterfilling",current,aod,score,off]:
        rows=[audit["task_level_longbench_vs_ruler_breakdown"][k] for k in runs]
        lines.append(row(names[name],*[num(v["longbench_all"][name]["official_longbench_score_mean"],4)
                                      for v in rows if "longbench_all" in v],
                         *[num(v["ruler_all"][name]["em_mean"],3) for v in rows]))
    emit("tasks",lines)
    lines=[]
    for name in methods:
        v=audit["pooled_460_summary"][name]["transitions"]
        lines.append(row(names[name],*[v[k] for k in ("c_to_c","c_to_i","i_to_c","i_to_i")],
                         pv(v["mcnemar"]["p_mcnemar_exact"])))
    emit("transitions",lines)


def systems():
    lines=[]
    for i,f in enumerate(files):
        ps = read(P/f"p7_runtime_{f}.json")["policies"]
        if i:
            lines.append(r"\midrule")
        for j,(k,v) in enumerate(ps.items()):
            cap=v["serving_capacity_estimate"]
            ms=v["measured_wall_clock_e2e"]
            lines.append(row(labels[i] if not j else "", names[k], *[f"{v[key]:.1f}" for key in (
                "cuda_live_cache_delta_mb","physical_persistent_mb","transient_single_layer_mb",
                "peak_prefill_device_mb","peak_decode_device_mb")],
                f"{v['total_compression_ms']/1000:.2f}",f"{v['tpot_ms_mean']:.1f}",
                f"{v['dequant_ms_per_tok']:.1f}",f"{1000/v['tpot_ms_mean']:.1f}",
                f"{ms['G_512_measured_wall_ms']/1000:.1f}",
                cap["max_sustainable_batch_size"],cap["projected_aggregate_tok_per_sec_at_max_batch"]))
    emit("systems",lines)
    lines=[]
    for model,label in (("qwen7b","Qwen"), ("llama8b","Llama")):
        for cfg,k in (("4x2048","8K"),("8x4096","32K")):
            ps=read(P/f"p6_streaming_{model}_{cfg}.json")["policies"]
            def v(key):
                x=ps[key]
                return f"{x['delayed_retrieval_em_mean']:.3f} / {x['final_step_kl_vs_full']:.6f}"
            lines.append(row(label+" "+k, f"{ps['full_kv']['delayed_retrieval_em_mean']:.3f}",
                 f"{ps['one_shot_cast']['delayed_retrieval_em_mean']:.3f}",
                 v("streaming_single_seal_out_err"),v("streaming_single_seal_cast"),v("forbidden_requantize_control")))
    emit("stream",lines)


def offline():
    ds=[read(P/f"p1_p3_p4_{f}.json") for f in files]
    lines=[]
    for pct in ("25pct","31pct"):
        for i,d in enumerate(ds):
            sweep=d["p3_horizon_sweep_"+pct]
            lines.append(row(labels[i], pct[:2],*[num(sweep[k]["test_dH_256_mean"]) for k in ("0","32","128","256","512","2048","inf")]))
        if pct=="25pct":
            lines.append(r"\midrule")
    emit("horizons",lines)
    lines=[]
    tags=["None","Random","Recent tokens","Attention frequency","Key residual","Value residual",
          "Combined residual","Current error","Contribution priority","Retrospective oracle"]
    for j,tag in enumerate(tags):
        values=[]
        for d in ds:
            methods=d["p1_ten_way_protection_ablation"]["4bit"]["1.00pct"]
            assert list(methods) == list(ds[0]["p1_ten_way_protection_ablation"]["4bit"]["1.00pct"])
            values.append(num(list(methods.values())[j]["dH_mean"]))
        lines.append(row(tag,*values))
    emit("priorities",lines)
    lines=[]
    for tag,key in (("Nonuniform post-rotary","kvquant_3bit_post_rope_approx"),
                    ("Importance mixing","mikv_25pct_faithful"),("Transform coding","aatc_whitened_3bit"),
                    ("Progressive reading","readkv_progressive_sim"),("Layerwise","kvtuner_layerwise"),
                    ("Rate-based","ratequant_waterfilling"),("Current error","current_output_error"),
                    ("Online AOD","finite_horizon_dH")):
        vs=[]
        for d in (ds[2],ds[5]):
            v=d["p4_contemporary_baselines"].get(key) or d["p3_objective_isolated_allocation"]["25pct"][key]
            vs.extend([f"{100*v.get('byte_ratio_mean',v.get('actual_byte_ratio')):.2f}",
                       num(v["test_dH_256_mean"]), "--" if key=="readkv_progressive_sim" else num(v["test_suffix_err_mean"])])
        lines.append(row(tag,*vs))
    emit("controls",lines)


if __name__=="__main__":
    primary()
    tests()
    live()
    systems()
    offline()
    print("Rebuilt AOD tables in output/pub2/tables")
