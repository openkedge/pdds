"""AAS Command Line Interface."""
from __future__ import annotations
import json
import sys
from pathlib import Path
if "/Users/joehe/openkedge/pdds/aas" not in sys.path:
    sys.path.insert(0, "/Users/joehe/openkedge/pdds/aas")
from typing import Optional
import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from aas.model import ASPProblem, Plan, SolutionStatus
from aas.optimization.decomposition import solve_decomposed_aas
from aas.optimization.exact_oracle import solve_exact_oracle
from aas.optimization.greedy import solve_greedy_heuristic
from aas.model.validator import validate_prospective_plan

app = typer.Typer(help="Assurance-Aware Semantic Scheduling (AAS) CLI")
console = Console()


def load_problem(path: Path) -> ASPProblem:
    if not path.exists():
        console.print(f"[red]Error: File {path} does not exist.[/red]")
        raise typer.Exit(1)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        problem = ASPProblem.model_validate(data)
        problem.validate_well_formedness()
        return problem
    except Exception as e:
        console.print(f"[red]Failed to load ASP problem from {path}: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def validate(json_path: Path):
    """Validate an ASP problem specification file."""
    problem = load_problem(json_path)
    console.print(f"[green]✓ ASP problem {json_path.name} is well-formed.[/green]")
    console.print(f"  Obligations: {len(problem.obligations)}")
    console.print(f"  Operations: {len(problem.operations)}")
    console.print(f"  Fault Domains: {len(problem.fault_domains)}")
    console.print(f"  Deadline: {problem.temporal.t_dead}s, Concurrency K_max: {problem.budgets.k_max}")


@app.command()
def solve(
    json_path: Path,
    oracle: bool = typer.Option(False, "--exact-oracle", "-o", help="Use independent exact oracle instead of LBBD"),
    greedy: bool = typer.Option(False, "--greedy", "-g", help="Use progress-based greedy heuristic"),
    export_json: Optional[Path] = typer.Option(None, "--export", "-e", help="Export plan results to JSON file"),
):
    """Solve an ASP instance and display the synthesized schedule."""
    problem = load_problem(json_path)
    console.print(f"[bold blue]Solving ASP instance: {json_path.name}...[/bold blue]")

    if oracle:
        console.print("[dim]Using Independent Exact Oracle (exhaustive STN search)[/dim]")
        plan = solve_exact_oracle(problem)
    elif greedy:
        console.print("[dim]Using Progress-Based Greedy Fallback Heuristic[/dim]")
        plan = solve_greedy_heuristic(problem)
    else:
        console.print("[dim]Using Production LBBD Optimizer (HiGHS Master + Authoritative Temporal)[/dim]")
        plan = solve_decomposed_aas(problem)

    _display_plan(problem, plan)

    if export_json:
        export_json.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]✓ Exported plan result to {export_json}[/green]")


@app.command()
def compare(json_path: Path):
    """Run both production optimizer and exact oracle to assert agreement."""
    problem = load_problem(json_path)
    console.print(f"[bold blue]Running dual validation comparison on {json_path.name}...[/bold blue]")

    console.print("  [1/2] Solving via Production LBBD Optimizer...")
    prod_plan = solve_decomposed_aas(problem)

    console.print("  [2/2] Solving via Independent Exact Oracle...")
    oracle_plan = solve_exact_oracle(problem)

    table = Table(title="Production Optimizer vs. Exact Oracle Agreement")
    table.add_column("Metric", style="cyan")
    table.add_column("Production LBBD", style="magenta")
    table.add_column("Exact Oracle", style="green")
    table.add_column("Verdict", style="bold")

    status_match = prod_plan.status == oracle_plan.status
    table.add_row(
        "Status",
        prod_plan.status.value,
        oracle_plan.status.value,
        "[green]MATCH[/green]" if status_match else "[red]MISMATCH[/red]",
    )

    if prod_plan.is_feasible and oracle_plan.is_feasible:
        cost_match = abs(prod_plan.total_cost - oracle_plan.total_cost) < 1e-4
        table.add_row(
            "Total Cost",
            f"${prod_plan.total_cost:.4f}",
            f"${oracle_plan.total_cost:.4f}",
            "[green]OPTIMAL MATCH[/green]" if cost_match else "[red]SUBOPTIMAL[/red]",
        )
        table.add_row(
            "Dispatch Time",
            f"{prod_plan.dispatch_time:.3f}s",
            f"{oracle_plan.dispatch_time:.3f}s",
            "INFO",
        )
        table.add_row(
            "Selected Ops",
            ", ".join(sorted(prod_plan.selected_operations)),
            ", ".join(sorted(oracle_plan.selected_operations)),
            "INFO",
        )

    console.print(table)


def _display_plan(problem: ASPProblem, plan: Plan):
    if not plan.is_feasible:
        console.print(Panel(
            f"[bold red]Solution Status: {plan.status.value}[/bold red]\n"
            f"Details: {plan.metadata.get("explanation", "No details available")}",
            title="Assurance Plan Synthesis",
            border_style="red",
        ))
        return

    table = Table(title=f"Admissible Plan (Status: {plan.status.value})")
    table.add_column("Operation", style="cyan")
    table.add_column("Role", style="magenta")
    table.add_column("Start (s)", style="green")
    table.add_column("Complete (s)", style="yellow")
    table.add_column("Cost ($)", style="white")

    manifest_ops = set()
    for obl_id, witnesses in plan.witness_assignments.items():
        manifest_ops.update(witnesses)

    for op_id in sorted(plan.selected_operations):
        st = plan.start_times.get(op_id, 0.0)
        ct = plan.completion_times.get(op_id, 0.0)
        c = problem.operations[op_id].cost
        roles = []
        if op_id in manifest_ops:
            for obl_id, witnesses in plan.witness_assignments.items():
                if op_id in witnesses:
                    roles.append(f"Witness({obl_id})")
        else:
            roles.append("Prerequisite")

        table.add_row(op_id, ", ".join(roles), f"{st:.3f}", f"{ct:.3f}", f"${c:.4f}")

    console.print(table)
    console.print(f"[bold]Target Proposal Dispatch Time:[/bold] [green]{plan.dispatch_time:.3f}s[/green]")
    console.print(f"[bold]Total Expenditure:[/bold] ${plan.total_cost:.4f} | [bold]Tokens:[/bold] {plan.total_tokens} | [bold]Risk:[/bold] {plan.total_risk:.2f}")




# ---------------------------------------------------------------------------
# Experiment Runner & Reproducibility CLI Commands (Phase 3)
# ---------------------------------------------------------------------------
exp_app = typer.Typer(name="experiment", help="AAS Experiment Runner and Reproducibility Suite")
app.add_typer(exp_app)


@exp_app.command("list")
def exp_list():
    """List all available experimental benchmarks and research questions."""
    table = Table(title="AAS Experimental Evaluation Benchmarks")
    table.add_column("Research Question", style="cyan")
    table.add_column("Focus", style="magenta")
    table.add_column("Command / Script", style="green")

    table.add_row("Main Comparative", "Section 8 & 9 Comparison (B1-B6)", "aas experiment main [--trials N]")
    table.add_row("RQ1 Freshness", "Theorem 1 JIT vs Staleness", "aas experiment freshness")
    table.add_row("RQ2 Diversity", "kappa_E Thresholds & Cost Frontier", "aas experiment efd")
    table.add_row("RQ3 Optimality", "Decomposition Gap vs Exact Oracle", "aas experiment optimality")
    table.add_row("RQ4 Replanning", "Algorithm 2 Repair vs Resynthesis", "aas experiment repair")
    table.add_row("RQ5 Diagnostics", "Consequential ADG Risk Stratification", "aas experiment diagnostics")
    table.add_row("RQ6 Scalability", "Master ILP & Subproblem Scaling", "aas experiment optimality")
    table.add_row("Section 14", "Systematic Ablation Studies (A-G)", "aas experiment ablations")
    console.print(table)


@exp_app.command("pilot")
def exp_pilot(trials: int = typer.Option(30, "--trials", "-t", help="Total pilot instances across 3 scenarios")):
    """Run a fast pilot evaluation across all benchmark scenarios."""
    from experiments.exp_main_comparative import run_main_comparative
    console.print(f"[bold green]Running AAS Pilot Benchmark ({trials} instances)...[/bold green]")
    run_main_comparative(total_instances=trials)


@exp_app.command("main")
def exp_main(trials: int = typer.Option(1200, "--trials", "-t", help="Total instances across 3 scenarios (default 1200)")):
    """Run the full main comparative evaluation suite."""
    from experiments.exp_main_comparative import run_main_comparative
    console.print(f"[bold green]Running Full Comparative Benchmark ({trials} instances)...[/bold green]")
    run_main_comparative(total_instances=trials)


@exp_app.command("freshness")
def exp_freshness(instances: int = typer.Option(15, "--instances", "-n", help="Instances per sweep point")):
    """Run RQ1: Temporal Freshness and Completion-Aware JIT Sweep."""
    from experiments.exp_freshness_sweep import run_freshness_sweep
    console.print(f"[bold green]Running RQ1 Freshness Sweep ({instances} instances/point)...[/bold green]")
    run_freshness_sweep(instances_per_point=instances)


@exp_app.command("efd")
def exp_efd(instances: int = typer.Option(20, "--instances", "-n", help="Instances per scenario per kappa")):
    """Run RQ2: Epistemic Fault Domain Diversity and Cost Frontier Sweep."""
    from experiments.exp_efd_sweep import run_efd_sweep
    console.print(f"[bold green]Running RQ2 EFD Diversity Sweep...[/bold green]")
    run_efd_sweep(instances_per_point=instances)


@exp_app.command("repair")
def exp_repair(trials: int = typer.Option(40, "--trials", "-t", help="Number of perturbation trials")):
    """Run RQ4: Adaptive Replanning vs Full Resynthesis Benchmark."""
    from experiments.exp_adaptive_repair import run_adaptive_repair_experiment
    console.print(f"[bold green]Running RQ4 Adaptive Repair Benchmark ({trials} trials)...[/bold green]")
    run_adaptive_repair_experiment(num_instances=trials)


@exp_app.command("diagnostics")
def exp_diag():
    """Run RQ5: Consequential Diagnostic Admission & Risk Stratification Benchmark."""
    from experiments.exp_diagnostics import run_diagnostics_experiment
    console.print(f"[bold green]Running RQ5 Consequential Diagnostics Benchmark...[/bold green]")
    run_diagnostics_experiment()


@exp_app.command("optimality")
def exp_opt(instances: int = typer.Option(30, "--instances", "-n", help="Instances for exact oracle comparison")):
    """Run RQ3 & RQ6: Optimality Gap and Solver Scalability Benchmark."""
    from experiments.exp_optimality_scale import run_optimality_comparison, run_scalability_sweep
    console.print(f"[bold green]Running RQ3 Optimality Gap Comparison ({instances} instances)...[/bold green]")
    run_optimality_comparison(num_instances=instances)
    console.print(f"[bold green]Running RQ6 Solver Scalability Sweep...[/bold green]")
    run_scalability_sweep()


@exp_app.command("ablations")
def exp_ablations_cmd(trials: int = typer.Option(60, "--trials", "-t", help="Instances for ablation study")):
    """Run Section 14: Systematic Single-Factor Ablation Studies."""
    from experiments.exp_ablations import run_ablation_studies
    console.print(f"[bold green]Running Section 14 Ablations ({trials} instances)...[/bold green]")
    run_ablation_studies(total_instances=trials)


@exp_app.command("figures")
def exp_figures():
    """Regenerate all publication-ready figures from saved raw results."""
    from experiments.export_figures import generate_all_figures
    console.print(f"[bold green]Regenerating publication figures from raw results...[/bold green]")
    generate_all_figures()
    console.print("[green]✓ Figures regenerated in experiments/results/figures/ and figures/[/green]")


@exp_app.command("tables")
def exp_tables():
    """Regenerate all publication-ready tables from saved raw results."""
    from experiments.export_tables import generate_all_tables
    console.print(f"[bold green]Regenerating publication tables from raw results...[/bold green]")
    generate_all_tables()
    console.print("[green]✓ Tables regenerated in experiments/results/tables/ and tables/[/green]")


if __name__ == "__main__":
    app()
