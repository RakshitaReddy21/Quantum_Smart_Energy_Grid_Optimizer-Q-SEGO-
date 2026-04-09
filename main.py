"""
main.py
========
Q-SEGO — Quantum Smart Energy Grid Optimizer
Main execution pipeline.

Run with:
    python main.py

What it does
------------
1.  Simulate a full year of smart-grid data
2.  Pick a representative "peak demand" hour
3.  Build the grid topology model
4.  Run Classical optimisation  → metrics
5.  Run Quantum-Inspired opt.   → metrics
6.  Compare results (print summary to console)
7.  Generate and save all visualisation charts
8.  Save data + results to outputs/
"""

import os, sys

# Ensure all local modules are importable regardless of working directory
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config.config        import DATA_CONFIG, OPT_CONFIG, OUTPUT_CONFIG
from data.grid_data_simulator import SmartGridDataSimulator
from models.grid_topology     import GridTopology
from models.optimizer         import ClassicalOptimizer, QuantumInspiredOptimizer
from utils.utils              import (get_logger, print_optimization_summary,
                                      summarise_dataframe, save_dataframe,
                                      save_results_json, timestamp_str,
                                      ensure_output_dirs)
from utils.visualizer         import save_all_charts


def run_pipeline():
    logger = get_logger("Q-SEGO.main")
    ts     = timestamp_str()
    ensure_output_dirs()

    # ── Step 1: Simulate Data ─────────────────────────────────────────────────
    logger.info("Step 1 — Generating synthetic smart-grid data …")
    sim = SmartGridDataSimulator()
    df  = sim.generate()

    stats = summarise_dataframe(df)
    logger.info(f"  Simulated {stats['rows']} hours | "
                f"mean demand={stats['demand_mean_mw']} MW | "
                f"renewable share={stats['renewable_share']} %")

    data_path = save_dataframe(df, f"grid_simulation_{ts}.csv")
    logger.info(f"  Data saved → {data_path}")

    # ── Step 2: Select demand scenario ───────────────────────────────────────
    # Use the 95th-percentile demand hour for a realistic stress test
    p95_demand = float(df["demand_mw"].quantile(0.95))
    logger.info(f"Step 2 — Stress-test scenario: demand = {p95_demand:.1f} MW "
                f"(95th percentile)")

    # ── Step 3: Build grid topology ───────────────────────────────────────────
    logger.info("Step 3 — Building grid topology …")
    grid_classical = GridTopology()
    grid_quantum   = GridTopology()   # separate instance for fair comparison

    # ── Step 4: Classical Optimisation ───────────────────────────────────────
    logger.info("Step 4 — Running Classical Optimizer …")
    classical_opt = ClassicalOptimizer()
    result_classical = classical_opt.optimize(grid_classical, p95_demand)
    print_optimization_summary(result_classical)

    # ── Step 5: Quantum-Inspired Optimisation ─────────────────────────────────
    logger.info("Step 5 — Running Quantum-Inspired Optimizer …")
    quantum_opt = QuantumInspiredOptimizer()
    result_quantum = quantum_opt.optimize(grid_quantum, p95_demand)
    print_optimization_summary(result_quantum)

    # ── Step 6: Side-by-side comparison ───────────────────────────────────────
    logger.info("Step 6 — Comparing methods …")
    _print_comparison(result_classical, result_quantum)

    # ── Step 7: Save results JSON ─────────────────────────────────────────────
    results_dict = {
        "timestamp"       : ts,
        "scenario_demand" : p95_demand,
        "data_stats"      : stats,
        "classical"       : _result_to_dict(result_classical),
        "quantum_inspired": _result_to_dict(result_quantum),
    }
    json_path = save_results_json(results_dict, f"optimization_results_{ts}.json")
    logger.info(f"  Results saved → {json_path}")

    # ── Step 8: Visualisations ────────────────────────────────────────────────
    logger.info("Step 7 — Generating visualisation charts …")
    chart_paths = save_all_charts(
        df,
        [result_classical, result_quantum],
        result_quantum.grid_state          # show quantum-optimised grid
    )
    for p in chart_paths:
        logger.info(f"  Chart saved → {p}")

    logger.info("✅ Q-SEGO pipeline complete. All outputs in ./outputs/")
    return results_dict, chart_paths


# ── helpers ───────────────────────────────────────────────────────────────────

def _print_comparison(r_classical, r_quantum):
    sep  = "─" * 58
    fmt  = "{:<28} {:>12} {:>12}"
    print(f"\n{'═'*58}")
    print("  CLASSICAL  vs  QUANTUM-INSPIRED  COMPARISON")
    print(f"{'═'*58}")
    print(fmt.format("Metric", "Classical", "Quantum"))
    print(sep)
    print(fmt.format("Transmission loss (MW)",
                     f"{r_classical.post_loss_mw:.2f}",
                     f"{r_quantum.post_loss_mw:.2f}"))
    print(fmt.format("Loss reduction (%)",
                     f"{r_classical.loss_reduction_pct:.1f}%",
                     f"{r_quantum.loss_reduction_pct:.1f}%"))
    print(fmt.format("Overloaded nodes",
                     str(r_classical.post_overload_nodes),
                     str(r_quantum.post_overload_nodes)))
    print(fmt.format("Operating cost (USD/hr)",
                     f"${r_classical.post_cost_usd:,.0f}",
                     f"${r_quantum.post_cost_usd:,.0f}"))
    print(fmt.format("Cost saving (USD/hr)",
                     f"${r_classical.cost_saving_usd:,.0f}",
                     f"${r_quantum.cost_saving_usd:,.0f}"))
    print(fmt.format("Solve time (s)",
                     f"{r_classical.solve_time_s:.4f}",
                     f"{r_quantum.solve_time_s:.4f}"))
    print(f"{'═'*58}\n")


def _result_to_dict(r) -> dict:
    return {
        "method"              : r.method,
        "converged"           : r.converged,
        "iterations"          : r.iterations,
        "solve_time_s"        : r.solve_time_s,
        "total_demand_mw"     : r.total_demand_mw,
        "pre_loss_mw"         : r.pre_loss_mw,
        "post_loss_mw"        : r.post_loss_mw,
        "loss_reduction_pct"  : r.loss_reduction_pct,
        "pre_overload_nodes"  : r.pre_overload_nodes,
        "post_overload_nodes" : r.post_overload_nodes,
        "pre_cost_usd"        : r.pre_cost_usd,
        "post_cost_usd"       : r.post_cost_usd,
        "cost_saving_usd"     : r.cost_saving_usd,
        "quantum_decision_vector": r.quantum_decision_vector,
    }


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_pipeline()