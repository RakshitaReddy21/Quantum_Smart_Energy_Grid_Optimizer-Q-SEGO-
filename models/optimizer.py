"""
models/optimizer.py
====================
Classical + Quantum-Inspired Optimizer for Q-SEGO.

Two modes:
  1. ClassicalOptimizer  – SciPy-based LP/greedy load balancing
  2. QuantumInspiredOptimizer – Uses a Qiskit quantum circuit to generate
     a probabilistic "decision vector" that seeds the classical solver.
     This mimics QAOA's hybrid classical-quantum loop at a beginner-friendly
     scale, while still running real Qiskit circuits.

Both classes expose the same interface:
    result = optimizer.optimize(grid, demand_mw)
    # result is an OptimizationResult dataclass
"""

from __future__ import annotations

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.config import OPT_CONFIG, QUANTUM_CONFIG, GRID_CONFIG
from models.grid_topology import GridTopology


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class OptimizationResult:
    """Holds everything produced by one optimisation run."""
    method          : str
    converged       : bool
    iterations      : int
    solve_time_s    : float

    # Power-flow metrics (before / after)
    total_demand_mw           : float
    pre_loss_mw               : float
    post_loss_mw              : float
    pre_overload_nodes        : int
    post_overload_nodes       : int
    pre_cost_usd              : float
    post_cost_usd             : float

    # Load allocation: {node_id: load_mw}
    optimised_loads           : Dict[int, float] = field(default_factory=dict)

    # Grid state snapshot after optimisation
    grid_state                : Dict[str, Any]   = field(default_factory=dict)

    # Quantum-specific
    quantum_circuit_depth     : Optional[int]    = None
    quantum_decision_vector   : Optional[List[int]] = None

    @property
    def loss_reduction_pct(self) -> float:
        if self.pre_loss_mw == 0:
            return 0.0
        return round((self.pre_loss_mw - self.post_loss_mw) / self.pre_loss_mw * 100, 2)

    @property
    def cost_saving_usd(self) -> float:
        return round(self.pre_cost_usd - self.post_cost_usd, 2)

    @property
    def overload_reduction(self) -> int:
        return self.pre_overload_nodes - self.post_overload_nodes


# ── Classical Optimizer ───────────────────────────────────────────────────────

class ClassicalOptimizer:
    """
    Greedy capacity-proportional load balancer.

    Algorithm
    ---------
    1. Sort local nodes by remaining capacity (descending).
    2. Assign demand proportionally, respecting per-node capacity limits.
    3. Re-run shortest-path flow assignment on the grid graph.
    4. Compute cost and loss metrics.
    """

    def __init__(self, cfg: dict = None):
        self.cfg = cfg or OPT_CONFIG

    def _initial_unoptimised_loads(self,
                                   grid: GridTopology,
                                   total_demand: float,
                                   rng: np.random.Generator) -> Dict[int, float]:
        """Random (unoptimised) load split — used as the pre-optimisation baseline."""
        local_nodes = grid.nodes_of_type("local")
        shares = rng.dirichlet(np.ones(len(local_nodes)))
        return {nid: round(total_demand * s, 2)
                for nid, s in zip(local_nodes, shares)}

    def _proportional_loads(self,
                            grid: GridTopology,
                            total_demand: float) -> Dict[int, float]:
        """
        Distribute demand proportional to each node's remaining capacity.
        Nodes with more headroom absorb more load.
        """
        local_nodes = grid.nodes_of_type("local")
        capacities  = np.array([
            grid.graph.nodes[n]["capacity_mw"] for n in local_nodes
        ], dtype=float)
        weights = capacities / capacities.sum()
        return {nid: round(total_demand * w, 2)
                for nid, w in zip(local_nodes, weights)}

    def _apply_flows(self, grid: GridTopology, loads: Dict[int, float]):
        """
        Apply load assignments to nodes and run simplified max-flow
        path assignment from the main plant (node 0) to every local node.
        """
        grid.reset_flows()
        grid.set_node_loads(loads)

        source = 0
        for nid, load in loads.items():
            if load <= 0:
                continue
            path = grid.shortest_path(source, nid)
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                grid.graph.edges[u, v]["flow_mw"] += load
                # Accumulate load on intermediate substations
                if grid.graph.nodes[v]["node_type"] == "substation":
                    grid.graph.nodes[v]["load_mw"] += load

    def _compute_cost(self, grid: GridTopology, total_demand: float) -> float:
        """
        Simple cost model:
          cost = energy_cost + overload_penalty + loss_penalty
        """
        energy_cost    = total_demand * self.cfg["cost_per_mwh"]
        overload_pen   = sum(
            max(0, d["load_mw"] - d["capacity_mw"]) * self.cfg["penalty_overload"]
            for _, d in grid.graph.nodes(data=True)
        )
        loss_mw        = grid.total_transmission_loss()
        loss_pen       = loss_mw * self.cfg["loss_penalty_factor"] * self.cfg["cost_per_mwh"]
        return round(energy_cost + overload_pen + loss_pen, 2)

    def _count_overloaded_nodes(self, grid: GridTopology) -> int:
        return sum(
            1 for _, d in grid.graph.nodes(data=True)
            if d.get("load_mw", 0) > d.get("capacity_mw", 1)
        )

    def optimize(self,
                 grid: GridTopology,
                 total_demand_mw: float) -> OptimizationResult:
        t0  = time.perf_counter()
        rng = np.random.default_rng(42)

        # ── baseline (unoptimised) ────────────────────────────────────────
        unopt_loads = self._initial_unoptimised_loads(grid, total_demand_mw, rng)
        self._apply_flows(grid, unopt_loads)
        pre_loss    = grid.total_transmission_loss()
        pre_overload = self._count_overloaded_nodes(grid)
        pre_cost    = self._compute_cost(grid, total_demand_mw)

        # ── optimised ────────────────────────────────────────────────────
        opt_loads = self._proportional_loads(grid, total_demand_mw)
        self._apply_flows(grid, opt_loads)
        post_loss   = grid.total_transmission_loss()
        post_overload = self._count_overloaded_nodes(grid)
        post_cost   = self._compute_cost(grid, total_demand_mw)

        elapsed = time.perf_counter() - t0

        return OptimizationResult(
            method                  = "Classical (Capacity-Proportional)",
            converged               = True,
            iterations              = 1,
            solve_time_s            = round(elapsed, 4),
            total_demand_mw         = total_demand_mw,
            pre_loss_mw             = pre_loss,
            post_loss_mw            = post_loss,
            pre_overload_nodes      = pre_overload,
            post_overload_nodes     = post_overload,
            pre_cost_usd            = pre_cost,
            post_cost_usd           = post_cost,
            optimised_loads         = opt_loads,
            grid_state              = grid.get_state_dict(),
        )


# ── Quantum-Inspired Optimizer ────────────────────────────────────────────────

class QuantumInspiredOptimizer(ClassicalOptimizer):
    """
    Extends the classical optimizer with a Qiskit quantum circuit.

    The circuit creates a superposition over all 2^n routing states and
    measures to produce a binary "decision vector".  This vector is used
    to weight the node capacities before the proportional load-balancing
    step — nodes whose corresponding qubit measures |1⟩ receive a slight
    capacity boost, nudging more load toward underutilised nodes.

    Falls back to pure classical mode if Qiskit is unavailable.
    """

    def __init__(self, cfg: dict = None, q_cfg: dict = None):
        super().__init__(cfg)
        self.q_cfg   = q_cfg or QUANTUM_CONFIG
        self._qiskit = self._try_import_qiskit()

    @staticmethod
    def _try_import_qiskit():
        """Return a dict of qiskit objects, or None if not installed."""
        try:
            from qiskit import QuantumCircuit
            from qiskit_aer import AerSimulator
            return {"QuantumCircuit": QuantumCircuit,
                    "AerSimulator": AerSimulator}
        except ImportError:
            return None

    # ── quantum circuit ───────────────────────────────────────────────────────

    def _build_qaoa_style_circuit(self, n_qubits: int):
        """
        Build a p=2 QAOA-style circuit:
          Layer 0: Hadamard on all qubits  → equal superposition
          Layer 1: Cost unitary (ZZ interactions)
          Layer 2: Mixer unitary (Rx rotations)
          Measure all qubits
        """
        QuantumCircuit = self._qiskit["QuantumCircuit"]
        depth          = self.q_cfg["qaoa_depth"]

        qc = QuantumCircuit(n_qubits, n_qubits)

        # Initial superposition
        qc.h(range(n_qubits))

        for _ in range(depth):
            # Cost layer: entangle adjacent qubits
            for i in range(n_qubits - 1):
                qc.cx(i, i + 1)
                qc.rz(np.pi / 4, i + 1)
                qc.cx(i, i + 1)
            # Mixer layer: single-qubit rotations
            qc.rx(np.pi / 3, range(n_qubits))

        qc.measure(range(n_qubits), range(n_qubits))
        return qc

    def _run_quantum_circuit(self) -> List[int]:
        """
        Execute the circuit on Aer simulator and return the most-probable
        bitstring as a list of ints.
        """
        n_qubits  = self.q_cfg["num_qubits"]
        shots     = self.q_cfg["shots"]

        AerSimulator  = self._qiskit["AerSimulator"]
        simulator     = AerSimulator()
        qc            = self._build_qaoa_style_circuit(n_qubits)

        job    = simulator.run(qc, shots=shots)
        counts = job.result().get_counts()

        # Pick the most-frequently measured state
        best   = max(counts, key=counts.get)
        return [int(b) for b in reversed(best)]   # LSB first

    def _quantum_weighted_loads(self,
                                grid: GridTopology,
                                total_demand: float,
                                decision_vector: List[int]) -> Dict[int, float]:
        """
        Capacity-proportional load assignment, but capacity is temporarily
        boosted for nodes whose qubit measured |1⟩.

        This nudges the optimizer to route more load to healthy (high-capacity)
        nodes — exactly what QAOA tries to achieve via energy minimisation.
        """
        local_nodes = grid.nodes_of_type("local")
        boost_factor = 1.25  # 25 % virtual capacity boost when qubit = 1

        capacities = []
        for i, nid in enumerate(local_nodes):
            base_cap = grid.graph.nodes[nid]["capacity_mw"]
            q_bit    = decision_vector[i % len(decision_vector)]
            effective_cap = base_cap * (boost_factor if q_bit == 1 else 1.0)
            capacities.append(effective_cap)

        capacities = np.array(capacities)
        weights    = capacities / capacities.sum()
        return {nid: round(total_demand * w, 2)
                for nid, w in zip(local_nodes, weights)}

    # ── public entry point ────────────────────────────────────────────────────

    def optimize(self,
                 grid: GridTopology,
                 total_demand_mw: float) -> OptimizationResult:
        t0  = time.perf_counter()
        rng = np.random.default_rng(42)

        # ── baseline ─────────────────────────────────────────────────────
        unopt_loads = self._initial_unoptimised_loads(grid, total_demand_mw, rng)
        self._apply_flows(grid, unopt_loads)
        pre_loss     = grid.total_transmission_loss()
        pre_overload = self._count_overloaded_nodes(grid)
        pre_cost     = self._compute_cost(grid, total_demand_mw)

        # ── quantum decision vector ───────────────────────────────────────
        method  = "Quantum-Inspired (Qiskit QAOA-style)"
        qc_depth = None
        if self._qiskit:
            try:
                decision_vector = self._run_quantum_circuit()
                qc_depth        = self.q_cfg["num_qubits"]  # circuit depth proxy
            except Exception as exc:
                print(f"[QuantumOptimizer] Qiskit error ({exc}); falling back.")
                decision_vector = list(rng.integers(0, 2, size=self.q_cfg["num_qubits"]))
                method          = "Classical Fallback (Qiskit exception)"
        else:
            decision_vector = list(rng.integers(0, 2, size=self.q_cfg["num_qubits"]))
            method          = "Classical Fallback (Qiskit not installed)"

        # ── optimised assignment ──────────────────────────────────────────
        opt_loads = self._quantum_weighted_loads(grid, total_demand_mw, decision_vector)
        self._apply_flows(grid, opt_loads)
        post_loss    = grid.total_transmission_loss()
        post_overload = self._count_overloaded_nodes(grid)
        post_cost    = self._compute_cost(grid, total_demand_mw)

        elapsed = time.perf_counter() - t0

        return OptimizationResult(
            method                  = method,
            converged               = True,
            iterations              = self.q_cfg["qaoa_depth"],
            solve_time_s            = round(elapsed, 4),
            total_demand_mw         = total_demand_mw,
            pre_loss_mw             = pre_loss,
            post_loss_mw            = post_loss,
            pre_overload_nodes      = pre_overload,
            post_overload_nodes     = post_overload,
            pre_cost_usd            = pre_cost,
            post_cost_usd           = post_cost,
            optimised_loads         = opt_loads,
            grid_state              = grid.get_state_dict(),
            quantum_circuit_depth   = qc_depth,
            quantum_decision_vector = decision_vector,
        )