"""
utils/visualizer.py
====================
All matplotlib / seaborn visualisations for Q-SEGO.

Charts produced
---------------
1. demand_supply_overview   – demand vs renewables over a sample week
2. demand_heatmap           – hourly demand heat-map (hour × day-of-week)
3. optimization_comparison  – before vs after: losses, costs, overloads
4. node_utilisation_bar     – per-node load vs capacity after optimisation
5. quantum_circuit_diagram  – textual / matplotlib rendering of the Qiskit circuit
6. save_all                 – convenience wrapper to produce all charts
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless — no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from typing import Optional, List
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.config import OUTPUT_CONFIG

# Consistent colour palette
PALETTE = {
    "demand"     : "#E63946",
    "solar"      : "#F4A261",
    "wind"       : "#2A9D8F",
    "conventional": "#457B9D",
    "loss"       : "#6D6875",
    "before"     : "#E76F51",
    "after"      : "#2A9D8F",
    "bg"         : "#F8F9FA",
    "grid"       : "#DEE2E6",
}

PLOTS_DIR = OUTPUT_CONFIG["plots_dir"]


def _ensure_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)


def _save(fig: plt.Figure, filename: str) -> str:
    _ensure_dir()
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    return path


# ── 1. Demand vs Supply Overview ──────────────────────────────────────────────

def demand_supply_overview(df: pd.DataFrame,
                           sample_days: int = 7,
                           filename: str = "01_demand_supply_overview.png") -> str:
    """
    Stacked area chart showing demand vs renewable + conventional supply
    for `sample_days` days (default: one week).
    """
    subset = df.head(sample_days * 24).copy()
    x      = range(len(subset))
    hours  = [f"Day {i // 24 + 1}\n{i % 24:02d}h" if i % 12 == 0 else ""
              for i in x]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), facecolor=PALETTE["bg"])
    fig.suptitle("⚡ Smart Grid – Demand vs Supply Overview",
                 fontsize=15, fontweight="bold", color="#2D2D2D")

    # Upper panel: stacked supply areas
    ax = axes[0]
    ax.set_facecolor(PALETTE["bg"])
    ax.stackplot(x,
                 subset["solar_supply_mw"],
                 subset["wind_supply_mw"],
                 subset["conventional_mw"],
                 labels=["Solar", "Wind", "Conventional"],
                 colors=[PALETTE["solar"], PALETTE["wind"], PALETTE["conventional"]],
                 alpha=0.85)
    ax.plot(x, subset["demand_mw"], color=PALETTE["demand"],
            linewidth=2, linestyle="--", label="Demand")
    ax.set_ylabel("Power (MW)", fontsize=11)
    ax.set_title("Energy Supply Stack vs Demand", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xticks(range(0, len(x), 12))
    ax.set_xticklabels([hours[i] for i in range(0, len(x), 12)], fontsize=8)
    ax.grid(color=PALETTE["grid"], linewidth=0.5)

    # Lower panel: transmission loss
    ax2 = axes[1]
    ax2.set_facecolor(PALETTE["bg"])
    ax2.fill_between(x, subset["transmission_loss_mw"],
                     color=PALETTE["loss"], alpha=0.6, label="Transmission Loss")
    ax2.set_ylabel("Loss (MW)", fontsize=11)
    ax2.set_title("Transmission Losses", fontsize=12)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.set_xticks(range(0, len(x), 12))
    ax2.set_xticklabels([hours[i] for i in range(0, len(x), 12)], fontsize=8)
    ax2.grid(color=PALETTE["grid"], linewidth=0.5)

    plt.tight_layout()
    return _save(fig, filename)


# ── 2. Demand Heatmap ─────────────────────────────────────────────────────────

def demand_heatmap(df: pd.DataFrame,
                   filename: str = "02_demand_heatmap.png") -> str:
    """
    Pivot table: rows = hour of day (0–23), columns = day of week.
    Colour encodes average demand.
    """
    pivot = df.groupby(["hour_of_day", "day_of_week"])["demand_mw"].mean().unstack()
    pivot.columns = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    fig, ax = plt.subplots(figsize=(10, 8), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r",
                   origin="upper", vmin=pivot.values.min(), vmax=pivot.values.max())

    ax.set_xticks(range(7))
    ax.set_xticklabels(pivot.columns, fontsize=10)
    ax.set_yticks(range(0, 24, 2))
    ax.set_yticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], fontsize=8)
    ax.set_xlabel("Day of Week", fontsize=11)
    ax.set_ylabel("Hour of Day", fontsize=11)
    ax.set_title("⚡ Average Energy Demand Heatmap (MW)", fontsize=13, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Avg Demand (MW)", fontsize=10)

    plt.tight_layout()
    return _save(fig, filename)


# ── 3. Optimization Comparison (Before vs After) ──────────────────────────────

def optimization_comparison(results: list,
                             filename: str = "03_optimization_comparison.png") -> str:
    """
    3-panel bar chart comparing classical vs quantum-inspired optimisation:
      Panel 1: Transmission loss (MW)
      Panel 2: Operating cost (USD/hr)
      Panel 3: Overloaded nodes
    """
    labels   = [r.method.split("(")[0].strip() for r in results]
    pre_loss = [r.pre_loss_mw  for r in results]
    pst_loss = [r.post_loss_mw for r in results]
    pre_cost = [r.pre_cost_usd for r in results]
    pst_cost = [r.post_cost_usd for r in results]
    pre_ov   = [r.pre_overload_nodes  for r in results]
    pst_ov   = [r.post_overload_nodes for r in results]

    x     = np.arange(len(results))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), facecolor=PALETTE["bg"])
    fig.suptitle("⚡ Q-SEGO: Before vs After Optimization",
                 fontsize=14, fontweight="bold", color="#2D2D2D")

    specs = [
        (axes[0], pre_loss, pst_loss, "Transmission Loss (MW)", "Transmission Loss"),
        (axes[1], pre_cost, pst_cost, "Operating Cost (USD/hr)", "Operating Cost"),
        (axes[2], pre_ov,   pst_ov,   "Overloaded Nodes",        "Grid Reliability"),
    ]

    for ax, pre, post, ylabel, title in specs:
        ax.set_facecolor(PALETTE["bg"])
        bars1 = ax.bar(x - width/2, pre,  width, label="Before",
                       color=PALETTE["before"], alpha=0.85, edgecolor="white")
        bars2 = ax.bar(x + width/2, post, width, label="After",
                       color=PALETTE["after"],  alpha=0.85, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.5)

        # Value labels on bars
        for bar in [*bars1, *bars2]:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01 * h,
                    f"{h:,.1f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    return _save(fig, filename)


# ── 4. Node Utilisation Bar ───────────────────────────────────────────────────

def node_utilisation_bar(grid_state: dict,
                         filename: str = "04_node_utilisation.png") -> str:
    """
    Horizontal bar chart showing load vs capacity per node after optimisation.
    """
    nodes = [n for n in grid_state["nodes"] if n["node_type"] != "source"]
    labels = [n["label"] for n in nodes]
    loads  = [n["load_mw"]     for n in nodes]
    caps   = [n["capacity_mw"] for n in nodes]
    utils  = [n["utilisation"] for n in nodes]

    colours = ["#E63946" if u > 1.0 else "#F4A261" if u > 0.85 else "#2A9D8F"
               for u in utils]

    y = np.arange(len(nodes))
    fig, ax = plt.subplots(figsize=(12, max(6, len(nodes) * 0.45)),
                           facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    ax.barh(y, caps, height=0.6, color="#DEE2E6", label="Capacity", edgecolor="white")
    ax.barh(y, loads, height=0.6, color=colours, alpha=0.85,
            label="Current Load", edgecolor="white")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Power (MW)", fontsize=11)
    ax.set_title("⚡ Node Load vs Capacity (Post-Optimization)", fontsize=13,
                 fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.5)

    legend_patches = [
        mpatches.Patch(color=PALETTE["after"],  label="Normal   (≤85%)"),
        mpatches.Patch(color=PALETTE["solar"],  label="Warning  (85–100%)"),
        mpatches.Patch(color=PALETTE["demand"], label="Overloaded (>100%)"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=9)
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.5)
    plt.tight_layout()
    return _save(fig, filename)


# ── 5. Quantum Circuit Diagram ────────────────────────────────────────────────

def quantum_circuit_diagram(num_qubits: int = 8,
                            filename: str = "05_quantum_circuit.png") -> str:
    """
    Draw a schematic of the QAOA-style circuit using matplotlib
    (works even if Qiskit draw() is unavailable).
    """
    fig, ax = plt.subplots(figsize=(14, max(5, num_qubits * 0.8)),
                           facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.axis("off")
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.5, num_qubits + 0.5)
    ax.set_title(f"⚛  QAOA-Style Quantum Circuit  ({num_qubits} qubits, p=2)",
                 fontsize=13, fontweight="bold", pad=12)

    gate_cols = {
        "H" : [1.0],
        "CX": [2.5, 5.5],
        "RZ": [3.5, 6.5],
        "RX": [4.5, 7.5],
        "M" : [9.5],
    }
    gate_colors = {"H":"#457B9D","CX":"#E76F51","RZ":"#2A9D8F",
                   "RX":"#F4A261","M":"#6D6875"}
    gate_labels = {"H":"H", "CX":"CX", "RZ":"Rz", "RX":"Rx", "M":"M"}

    for q in range(num_qubits):
        y = num_qubits - 1 - q
        # Qubit wire
        ax.plot([0, 13], [y, y], color="#ADB5BD", linewidth=1.2, zorder=1)
        ax.text(-0.1, y, f"q{q}", ha="right", va="center", fontsize=9,
                color="#2D2D2D")
        # Double wire after measurement
        ax.plot([10.0, 13], [y - 0.05, y - 0.05], color="#ADB5BD",
                linewidth=1.2, zorder=1)

    # Draw gates
    for gtype, cols in gate_cols.items():
        for col in cols:
            for q in range(num_qubits):
                y = num_qubits - 1 - q
                if gtype == "CX" and q < num_qubits - 1:
                    yb = num_qubits - 2 - q
                    ax.plot([col, col], [y, yb], color=gate_colors[gtype],
                            linewidth=1.5, zorder=2)
                    ax.plot(col, y,  "o", color=gate_colors[gtype],
                            markersize=8, zorder=3)
                    ax.plot(col, yb, "+", color="white", markersize=10,
                            zorder=4, markeredgewidth=2)
                else:
                    rect = mpatches.FancyBboxPatch(
                        (col - 0.25, y - 0.25), 0.5, 0.5,
                        boxstyle="round,pad=0.05",
                        linewidth=1, edgecolor="white",
                        facecolor=gate_colors[gtype], zorder=3
                    )
                    ax.add_patch(rect)
                    ax.text(col, y, gate_labels[gtype],
                            ha="center", va="center",
                            fontsize=8, color="white", fontweight="bold", zorder=4)

    # Layer labels
    for label, x in [("Init", 1.0), ("Cost Layer 1", 3.0),
                      ("Mixer L1", 4.5), ("Cost Layer 2", 6.0),
                      ("Mixer L2", 7.5), ("Measure", 9.5)]:
        ax.text(x, num_qubits + 0.3, label, ha="center", fontsize=8,
                color="#555", fontstyle="italic")

    plt.tight_layout()
    return _save(fig, filename)


# ── 6. Save All ───────────────────────────────────────────────────────────────

def save_all_charts(df: pd.DataFrame,
                    results: list,
                    grid_state: dict) -> List[str]:
    """
    Generate and save all Q-SEGO visualisation charts.

    Returns a list of file paths.
    """
    paths = []
    paths.append(demand_supply_overview(df))
    paths.append(demand_heatmap(df))
    paths.append(optimization_comparison(results))
    paths.append(node_utilisation_bar(grid_state))
    paths.append(quantum_circuit_diagram())
    return paths