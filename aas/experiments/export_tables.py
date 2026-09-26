# Publication Table Generator for AAS Experimental Evaluation.
from __future__ import annotations
import os
import json
import pandas as pd
from experiments.analysis import summarize_comparative_df

MANUSCRIPT_TAB_DIR = "/Users/joehe/openkedge/assuarnce/aas/tables"
AAS_TAB_DIR = "/Users/joehe/openkedge/pdds/aas/experiments/results/tables"

def export_main_comparison_table(csv_path: str, table_prefix: str = "tab1_main_comparison") -> None:
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    summary = summarize_comparative_df(df)
    md_lines = [
        "| Scheduler Policy | Valid Dispatch | Stale Failures | Correlated Failures | Safe Refusal | Mean Latency (s) | Total Cost ($) | Replan (ms) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    policy_display_names = {
        "B1_SERIAL_FORWARD": "Serial Forward (ASAP)",
        "B2_GREEDY_PORTFOLIO": "Greedy Cost Portfolio",
        "B3_STATIC_PARALLEL": "Static Parallel",
        "B4_FULL_AAS": "**AAS (Proposed)**",
        "B5_CONSTRAINT_FORWARD": "Constraint-Aware Forward",
        "B6_SEPARATE_SCHED": "Separate Sched (No Refinement)",
    }
    tex_rows = []
    for pol, dname in policy_display_names.items():
        if pol not in summary:
            continue
        s = summary[pol]
        n = s["total_trials"]
        v_str = f"{s["valid_admissions_pct"]}% ({s["valid_admissions_count"]}/{n})"
        st_str = f"{s["stale_failures_pct"]}% ({s["stale_failures_count"]}/{n})"
        cr_str = f"{s["correlated_failures_pct"]}% ({s["correlated_failures_count"]}/{n})"
        sr_str = f"{s["safe_refusals_pct"]}% ({s["safe_refusals_count"]}/{n})"
        lat_str = f"{s["mean_latency_sec"]:.2f} (p95: {s["p95_latency_sec"]:.2f})"
        cost_str = f"${s["mean_cost_dollars"]:.2f}"
        replan_str = f"{s["mean_replan_ms"]:.2f}" if s["mean_replan_ms"] > 0 else "---"
        md_lines.append(f"| {dname} | {v_str} | {st_str} | {cr_str} | {sr_str} | {lat_str} | {cost_str} | {replan_str} |")
        clean_dname = "\\textbf{AAS (Proposed)}" if "**" in dname else dname
        tex_rows.append(f"{clean_dname} & {v_str} & {st_str} & {cr_str} & {sr_str} & {lat_str} & {cost_str.replace('$', r'\$')} & {replan_str} \\\\".replace("%", r"\%"))
    md_content = "\n".join(md_lines) + "\n"
    tex_rows_str = "\n".join(tex_rows)
    tex_content = "\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\begin{tabularx}{\\textwidth}{lYYYYYYY}\n\\toprule\n\\textbf{Scheduler Policy} & \\textbf{Valid Dispatch} & \\textbf{Stale Failures} & \\textbf{Correlated Failures} & \\textbf{Safe Refusal} & \\textbf{Admitted Latency (s)} & \\textbf{Admitted Cost (\\$)} & \\textbf{Replan (ms)} \\\\\n\\midrule\n" + tex_rows_str + "\n\\bottomrule\n\\end{tabularx}\n\\caption{Mode A on 1,200 generated instances per policy. Outcome counts use all instances; latency and cost means condition on valid admission. The gateway scores candidate manifests retrospectively.}\n\\label{tab:evaluation-summary}\n\\end{table*}\n"
    for d in [AAS_TAB_DIR, MANUSCRIPT_TAB_DIR]:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{table_prefix}.md"), "w") as f_out:
            f_out.write(md_content)
        with open(os.path.join(d, f"{table_prefix}.tex"), "w") as f_out:
            f_out.write(tex_content)
    print(f"Exported {table_prefix} to Markdown and LaTeX.")

def export_ablation_table(csv_path: str, table_prefix: str = "tab3_ablations") -> None:
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    summary = summarize_comparative_df(df)
    md_lines = [
        "| Ablation Variant | Valid Admission (%) | Stale (%) | Correlated (%) | Safe Refusal (%) | Mean Latency (s) | Cost ($) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    tex_rows = []
    for pol, s in summary.items():
        n = s["total_trials"]
        v_str = f"{s["valid_admissions_pct"]}% ({s["valid_admissions_count"]}/{n})"
        st_str = f"{s["stale_failures_pct"]}% ({s["stale_failures_count"]}/{n})"
        cr_str = f"{s["correlated_failures_pct"]}% ({s["correlated_failures_count"]}/{n})"
        sr_str = f"{s["safe_refusals_pct"]}% ({s["safe_refusals_count"]}/{n})"
        lat_str = f"{s["mean_latency_sec"]:.2f}"
        cost_str = f"${s["mean_cost_dollars"]:.2f}"
        md_lines.append(f"| {pol} | {v_str} | {st_str} | {cr_str} | {sr_str} | {lat_str} | {cost_str} |")
        short_names = {
            "A_NO_EFD_SELECTION": "A: no EFD selection",
            "B_NO_JIT_SCHEDULING": "B: no JIT scheduling",
            "C_NO_ADAPTIVE_REPAIR": "C: no adaptive repair",
            "D_NO_RECEIPT_REUSE": "D: no receipt reuse",
            "E_SEPARATE_SCHED_NO_REFINEMENT": "E: no refinement",
            "F_GREEDY_FORWARD": "F: greedy forward",
            "G_FULL_AAS": "G: full AAS",
        }
        tex_rows.append(f"{short_names[pol]} & {v_str} & {st_str} & {cr_str} & {sr_str} & {lat_str} & {cost_str.replace('$', r'\$')} \\\\".replace("%", r"\%"))
    md_content = "\n".join(md_lines) + "\n"
    tex_rows_str = "\n".join(tex_rows)
    tex_content = "\\begin{table*}[t]\n\\centering\n\\small\n\\begin{tabularx}{\\textwidth}{L{0.23\\textwidth}YYYYYY}\n\\toprule\n\\textbf{Ablation Variant} & \\textbf{Valid (\\%)} & \\textbf{Stale (\\%)} & \\textbf{Corr (\\%)} & \\textbf{Refusal (\\%)} & \\textbf{Lat (s)} & \\textbf{Cost (\\$)} \\\\\n\\midrule\n" + tex_rows_str + "\n\\bottomrule\n\\end{tabularx}\n\\caption{General ablation study on the same 30 generated instances per policy. Latency and cost means condition on valid admission.}\n\\label{tab:ablations}\n\\end{table*}\n"
    for d in [AAS_TAB_DIR, MANUSCRIPT_TAB_DIR]:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{table_prefix}.md"), "w") as f_out:
            f_out.write(md_content)
        with open(os.path.join(d, f"{table_prefix}.tex"), "w") as f_out:
            f_out.write(tex_content)
    print(f"Exported {table_prefix} to Markdown and LaTeX.")


def export_mode_b_table(csv_path: str, table_prefix: str = "tab2_mode_b_enforced") -> None:
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    summary = summarize_comparative_df(df)

    md_lines = [
        "| Scheduler Policy | Valid Admitted | Stale Refused | Correlated Blocked | Explicit Safe Refusal | Mean Latency (s) | Cost ($) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    policy_display_names = {
        "B1_SERIAL_FORWARD": "Serial Forward (ASAP)",
        "B2_GREEDY_PORTFOLIO": "Greedy Cost Portfolio",
        "B3_STATIC_PARALLEL": "Static Parallel",
        "B4_FULL_AAS": "**AAS (Proposed)**",
        "B5_CONSTRAINT_FORWARD": "Constraint-Aware Forward",
        "B6_SEPARATE_SCHED": "Separate Sched (No Refinement)",
    }

    tex_rows = []
    for pol, dname in policy_display_names.items():
        if pol not in summary:
            continue
        s = summary[pol]
        n = s["total_trials"]
        v_str = f"{s["valid_admissions_pct"]}% ({s["valid_admissions_count"]}/{n})"
        st_str = f"{s["stale_failures_pct"]}% ({s["stale_failures_count"]}/{n})"
        cr_str = f"{s["correlated_failures_pct"]}% ({s["correlated_failures_count"]}/{n})"
        sr_str = f"{s["safe_refusals_pct"]}% ({s["safe_refusals_count"]}/{n})"
        lat_str = f"{s["mean_latency_sec"]:.2f}"
        cost_str = f"${s["mean_cost_dollars"]:.2f}"

        md_lines.append(f"| {dname} | {v_str} | {st_str} | {cr_str} | {sr_str} | {lat_str} | {cost_str} |")
        clean_dname = "\\textbf{AAS (Proposed)}" if "**" in dname else dname
        tex_rows.append(f"{clean_dname} & {v_str} & {st_str} & {cr_str} & {sr_str} & {lat_str} & {cost_str.replace('$', r'\$')} \\\\".replace("%", r"\%"))

    md_content = "\n".join(md_lines) + "\n"
    tex_rows_str = "\n".join(tex_rows)
    tex_content = f"""\\begin{{table*}}[t]
\\centering
\\small
\\begin{{tabularx}}{{\\textwidth}}{{lYYYYYY}}
\\toprule
\\textbf{{Scheduler Policy}} & \\textbf{{Valid Admitted}} & \\textbf{{Stale Refused}} & \\textbf{{Correlated Blocked}} & \\textbf{{Explicit Safe Refusal}} & \\textbf{{Admitted Latency (s)}} & \\textbf{{Admitted Cost (\\$)}} \\\\
\\midrule
{tex_rows_str}
\\bottomrule
\\end{{tabularx}}
\\caption{{Mode B on 1,200 generated instances per policy. The gateway blocks invalid candidates before physical proposal execution. Latency and cost means condition on valid admission.}}
\\label{{tab:mode-b-summary}}
\\end{{table*}}
"""

    for d in [AAS_TAB_DIR, MANUSCRIPT_TAB_DIR]:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{table_prefix}.md"), "w") as f_out:
            f_out.write(md_content)
        with open(os.path.join(d, f"{table_prefix}.tex"), "w") as f_out:
            f_out.write(tex_content)

    print(f"Exported {table_prefix} to Markdown and LaTeX.")

def generate_all_tables() -> None:
    raw_dir = "/Users/joehe/openkedge/pdds/aas/experiments/results/raw"
    csv_files = [f for f in os.listdir(raw_dir) if f.startswith("main_comparative") and f.endswith("_mode_a_retrospective.csv")]
    csv_files.sort(key=lambda x: os.path.getsize(os.path.join(raw_dir, x)), reverse=True)
    for f_name in csv_files:
        if f_name.startswith("main_comparative") and f_name.endswith("_mode_a_retrospective.csv"):
            export_main_comparison_table(os.path.join(raw_dir, f_name))
            break
    for f_name in sorted(os.listdir(raw_dir), key=lambda x: os.path.getsize(os.path.join(raw_dir, x)), reverse=True):
        if f_name.startswith("main_comparative") and f_name.endswith("_mode_b_enforced_gateway.csv"):
            export_mode_b_table(os.path.join(raw_dir, f_name))
            break
    abl_path = os.path.join(raw_dir, "ablations.csv")
    if os.path.exists(abl_path):
        export_ablation_table(abl_path)

if __name__ == "__main__":
    generate_all_tables()
