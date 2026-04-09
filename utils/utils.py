"""
utils/utils.py
===============
Shared utility functions used across the Q-SEGO project.

Sections
--------
1. Logging helpers
2. Cost & loss calculation functions
3. Constraint validators
4. Metrics reporter
5. File I/O helpers
"""

from __future__ import annotations

import os
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, List, Optional
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.config import OPT_CONFIG, OUTPUT_CONFIG


# ── 1. Logging ────────────────────────────────────────────────────────────────

def get_logger(name: str = "Q-SEGO") -> logging.Logger:
    """Return a consistently-formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S"
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, OUTPUT_CONFIG["log_level"], logging.INFO))
    return logger


# ── 2. Cost & Loss Functions ──────────────────────────────────────────────────

def compute_transmission_loss(flow_mw: float, loss_rate: float) -> float:
    """
    Calculate power lost on a single transmission line.

    Parameters
    ----------
    flow_mw   : power flowing through the line (MW)
    loss_rate : fraction lost per unit flow (e.g. 0.03 = 3 %)

    Returns
    -------
    float : power lost (MW)
    """
    return max(0.0, flow_mw * loss_rate)


def compute_energy_cost(demand_mw: float,
                        duration_h: float = 1.0,
                        cost_per_mwh: Optional[float] = None) -> float:
    """
    Compute the raw energy procurement cost.

    Parameters
    ----------
    demand_mw    : power demand (MW)
    duration_h   : time window in hours
    cost_per_mwh : price in USD/MWh (defaults to config value)

    Returns
    -------
    float : cost in USD
    """
    rate = cost_per_mwh or OPT_CONFIG["cost_per_mwh"]
    return round(demand_mw * duration_h * rate, 2)


def compute_total_cost(demand_mw: float,
                       loss_mw: float,
                       overloaded_nodes: int,
                       duration_h: float = 1.0) -> float:
    """
    Full cost function used by the optimiser:
      total_cost = energy_cost + loss_penalty + overload_penalty

    Overloads are extremely expensive — this drives the optimiser
    to avoid them at all costs.
    """
    energy_cost   = compute_energy_cost(demand_mw, duration_h)
    loss_penalty  = loss_mw * OPT_CONFIG["loss_penalty_factor"] * OPT_CONFIG["cost_per_mwh"]
    overload_pen  = overloaded_nodes * OPT_CONFIG["penalty_overload"]
    return round(energy_cost + loss_penalty + overload_pen, 2)


# ── 3. Constraint Validators ──────────────────────────────────────────────────

def check_demand_satisfaction(assigned_loads: Dict[int, float],
                              total_demand: float,
                              tolerance: float = 0.01) -> bool:
    """
    Verify that the sum of assigned loads matches total demand within tolerance.

    Returns True if satisfied, False otherwise.
    """
    assigned_total = sum(assigned_loads.values())
    delta = abs(assigned_total - total_demand)
    return delta / max(total_demand, 1e-6) <= tolerance


def check_node_capacity(node_id: int,
                        load_mw: float,
                        capacity_mw: float) -> Dict[str, Any]:
    """
    Check whether a single node is within its capacity limit.

    Returns a status dict.
    """
    utilisation = load_mw / capacity_mw if capacity_mw > 0 else 0.0
    return {
        "node_id"     : node_id,
        "load_mw"     : round(load_mw, 2),
        "capacity_mw" : round(capacity_mw, 2),
        "utilisation" : round(utilisation, 4),
        "status"      : "OVERLOADED" if load_mw > capacity_mw else
                        "WARNING"    if utilisation > 0.85 else "OK",
    }


def check_transmission_capacity(flow_mw: float,
                                 capacity_mw: float) -> str:
    """Return 'OK', 'WARNING' (>80 %), or 'OVERLOADED' (>100 %)."""
    if capacity_mw <= 0:
        return "UNKNOWN"
    ratio = flow_mw / capacity_mw
    if ratio > 1.0:
        return "OVERLOADED"
    if ratio > 0.80:
        return "WARNING"
    return "OK"


# ── 4. Metrics Reporter ───────────────────────────────────────────────────────

def print_optimization_summary(result) -> None:
    """Pretty-print an OptimizationResult to the console."""
    sep = "=" * 60
    print(f"\n{sep}")
    print("  Q-SEGO OPTIMIZATION SUMMARY")
    print(sep)
    print(f"  Method          : {result.method}")
    print(f"  Converged       : {result.converged}")
    print(f"  Solve time      : {result.solve_time_s:.4f} s")
    print(f"  Total demand    : {result.total_demand_mw:.1f} MW")
    print()
    print("  ── Power Losses ──────────────────────────────────────")
    print(f"  Before opt.     : {result.pre_loss_mw:.2f} MW")
    print(f"  After  opt.     : {result.post_loss_mw:.2f} MW")
    print(f"  Reduction       : {result.loss_reduction_pct:.1f} %")
    print()
    print("  ── Overloaded Nodes ──────────────────────────────────")
    print(f"  Before opt.     : {result.pre_overload_nodes}")
    print(f"  After  opt.     : {result.post_overload_nodes}")
    print(f"  Improvement     : {result.overload_reduction}")
    print()
    print("  ── Operating Costs (USD/hr) ──────────────────────────")
    print(f"  Before opt.     : ${result.pre_cost_usd:,.2f}")
    print(f"  After  opt.     : ${result.post_cost_usd:,.2f}")
    print(f"  Saving          : ${result.cost_saving_usd:,.2f}")
    if result.quantum_decision_vector:
        print()
        print("  ── Quantum Info ──────────────────────────────────────")
        print(f"  Circuit depth   : {result.quantum_circuit_depth} qubits")
        print(f"  Decision vector : {result.quantum_decision_vector}")
    print(sep + "\n")


def summarise_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Return key statistics for the simulated data."""
    return {
        "rows"            : len(df),
        "demand_mean_mw"  : round(df["demand_mw"].mean(), 2),
        "demand_max_mw"   : round(df["demand_mw"].max(), 2),
        "demand_min_mw"   : round(df["demand_mw"].min(), 2),
        "solar_mean_mw"   : round(df["solar_supply_mw"].mean(), 2),
        "wind_mean_mw"    : round(df["wind_supply_mw"].mean(), 2),
        "avg_loss_mw"     : round(df["transmission_loss_mw"].mean(), 2),
        "renewable_share" : round(
            (df["solar_supply_mw"] + df["wind_supply_mw"]).sum()
            / df["total_supply_mw"].sum() * 100, 2
        ),
    }


# ── 5. File I/O ───────────────────────────────────────────────────────────────

def ensure_output_dirs() -> None:
    """Create output directories if they don't exist."""
    for d in [OUTPUT_CONFIG["results_dir"],
              OUTPUT_CONFIG["plots_dir"],
              OUTPUT_CONFIG["data_dir"]]:
        os.makedirs(d, exist_ok=True)


def save_dataframe(df: pd.DataFrame, filename: str) -> str:
    """Save a DataFrame as CSV to the data output directory."""
    ensure_output_dirs()
    path = os.path.join(OUTPUT_CONFIG["data_dir"], filename)
    df.to_csv(path, index=False)
    return path


def save_results_json(result_dict: Dict[str, Any], filename: str) -> str:
    """Save an optimisation result dict as JSON."""
    ensure_output_dirs()
    path = os.path.join(OUTPUT_CONFIG["results_dir"], filename)
    with open(path, "w") as fh:
        json.dump(result_dict, fh, indent=2, default=str)
    return path


def timestamp_str() -> str:
    """Return a compact timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")