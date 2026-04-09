"""
config/config.py
================
Central configuration for Q-SEGO.
All tunable parameters live here — no magic numbers in the code.
"""

# ── Grid Topology ────────────────────────────────────────────────────────────
GRID_CONFIG = {
    "num_substations": 6,          # Regional distribution substations
    "num_local_nodes": 12,         # End-distribution nodes (neighbourhoods / factories)
    "substation_capacity_mw": 250, # Max load each substation can handle (MW)
    "local_node_capacity_mw": 80,  # Max load each local node can handle (MW)
    "transmission_loss_pct": 0.03, # 3 % default line-loss factor
    "max_transmission_mw": 300,    # Max flow on any single transmission line
}

# ── Data Simulation ──────────────────────────────────────────────────────────
DATA_CONFIG = {
    "num_samples": 8760,           # One full year of hourly data
    "random_seed": 42,
    "base_demand_mw": 200,         # Baseline demand
    "peak_demand_mw": 650,         # Absolute peak demand
    "noise_std": 15,               # Gaussian noise on demand (MW)
    "temp_min_c": -5,              # Minimum ambient temperature
    "temp_max_c": 42,              # Maximum ambient temperature
}

# ── Optimization ─────────────────────────────────────────────────────────────
OPT_CONFIG = {
    "algorithm": "quantum_inspired",   # Options: "classical", "quantum_inspired"
    "max_iterations": 500,
    "tolerance": 1e-4,
    "penalty_overload": 1000,          # Cost penalty per MW of overload
    "cost_per_mwh": 45.0,              # Baseline energy cost (USD / MWh)
    "loss_penalty_factor": 10.0,       # Cost multiplier for transmission losses
}

# ── Quantum Circuit ──────────────────────────────────────────────────────────
QUANTUM_CONFIG = {
    "num_qubits": 8,     # Qubits used in the QAOA-style circuit
    "shots": 512,        # Number of circuit measurement shots
    "qaoa_depth": 2,     # QAOA repetition depth (p-value)
    "backend": "aer_simulator",
}

# ── Output / Logging ─────────────────────────────────────────────────────────
OUTPUT_CONFIG = {
    "results_dir": "outputs",
    "plots_dir": "outputs/plots",
    "data_dir": "outputs/data",
    "log_level": "INFO",          # DEBUG | INFO | WARNING | ERROR
}