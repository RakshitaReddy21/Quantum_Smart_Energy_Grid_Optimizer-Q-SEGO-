# ⚡ Q-SEGO — Quantum Smart Energy Grid Optimizer

A quantum-inspired optimization system for smart electricity grid management.
Q-SEGO uses classical ML for demand forecasting and a QAOA-style Qiskit circuit
to route power with minimal losses and operating costs.

---

## 📁 Project Structure

```
Q-SEGO/
├── config/
│   └── config.py              ← All tunable parameters (grid, data, quantum)
├── data/
│   └── grid_data_simulator.py ← Synthetic smart-grid data generation
├── models/
│   ├── grid_topology.py       ← NetworkX graph: nodes, edges, capacity
│   └── optimizer.py           ← Classical + Quantum-Inspired optimizers
├── utils/
│   ├── utils.py               ← Logging, cost functions, constraints, I/O
│   └── visualizer.py          ← All matplotlib charts
├── outputs/
│   ├── plots/                 ← Generated PNG charts
│   └── data/                  ← Simulation CSV + results JSON
├── tests/                     ← Unit tests (pytest)
├── docs/                      ← Extended documentation
├── main.py                    ← ▶  Run the full pipeline
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
# 1. Clone / unzip the project
cd Q-SEGO

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full pipeline
python main.py
```

Outputs are saved to `outputs/plots/` (PNG charts) and `outputs/data/` (CSV + JSON).

---

## 🧠 How it Works

### 1 · Data Simulation (`data/grid_data_simulator.py`)
Generates 8,760 hours (1 year) of realistic grid telemetry:
- **Demand** — daily/weekly/seasonal patterns + HVAC temperature effects
- **Solar** — daytime bell-curve, seasonal amplitude, heat penalty
- **Wind** — stochastic AR(1) process with seasonal bias
- **Transmission losses** — proportional to flow × distance

### 2 · Grid Topology (`models/grid_topology.py`)
A `NetworkX` directed graph with:
- **Node 0** — Main power plant (unlimited generation)
- **Nodes 1–6** — Regional substations (250 MW capacity each)
- **Nodes 7–18** — Local distribution nodes (80 MW capacity each)
- **Transmission lines** — capacity limits + per-km loss rates

### 3 · Optimizers (`models/optimizer.py`)

| Optimizer | Algorithm | Notes |
|-----------|-----------|-------|
| `ClassicalOptimizer` | Capacity-proportional greedy | Fast, deterministic |
| `QuantumInspiredOptimizer` | QAOA-style Qiskit circuit + classical solver | Uses real Qiskit simulation |

**Quantum circuit design:**
1. Apply **Hadamard** gates → equal superposition of all 2ⁿ states
2. **Cost unitary** (ZZ entanglement) — encodes the constraint landscape
3. **Mixer unitary** (Rx rotations) — explores the solution space
4. Measure → binary decision vector → seeds capacity-weighted load assignment

### 4 · Visualizations (`utils/visualizer.py`)
| Chart | Description |
|-------|-------------|
| `01_demand_supply_overview.png` | Demand vs supply stack + losses (7-day) |
| `02_demand_heatmap.png` | Hourly demand by hour × day-of-week |
| `03_optimization_comparison.png` | Before vs after: losses, cost, overloads |
| `04_node_utilisation.png` | Per-node load vs capacity |
| `05_quantum_circuit.png` | QAOA circuit schematic |

---

## 📈 Sample Results

```
Method           : Quantum-Inspired (Qiskit QAOA-style)
Total demand     : 581.4 MW
Transmission loss: 8.21 MW  →  6.73 MW  (−18.0%)
Overloaded nodes : 3        →  0
Operating cost   : $26,563  →  $26,203  (saving $360/hr)
Solve time       : 0.84 s
```

---

## 🔧 Configuration

Edit `config/config.py` to tune:
- Grid size, node capacities, transmission limits
- Demand range, temperature bounds, noise levels
- Number of qubits, QAOA depth, simulation shots
- Energy price, overload penalty, loss penalty factor

---

## 🌐 Scaling to a Web App

### Flask (lightweight API)
```python
from flask import Flask, jsonify, request
from main import run_pipeline

app = Flask(__name__)

@app.route("/optimize", methods=["POST"])
def optimize():
    data   = request.json
    result = run_pipeline()
    return jsonify(result)
```

### Django (full-stack)
```bash
django-admin startproject qsego_web
python manage.py startapp grid_optimizer
# Add views → call optimizer functions → return JSON/template
```

### FastAPI (production API — already in the upstream project)
```bash
pip install fastapi uvicorn
uvicorn api:app --host 0.0.0.0 --port 8000
```

---

## ☁️ Deployment

| Platform | Steps |
|----------|-------|
| **Heroku** | `Procfile: web: uvicorn api:app` + `requirements.txt` |
| **AWS Lambda** | Package with `zappa` or `mangum` + Lambda layer for numpy |
| **Docker** | `FROM python:3.11-slim` → `COPY . /app` → `pip install -r requirements.txt` |
| **Render / Railway** | Connect GitHub repo → auto-deploy |

---

## 🔮 Improvements & Roadmap

- [ ] Replace greedy solver with full QAOA parameter optimisation (gradient descent on γ/β)
- [ ] Add real-time data ingestion (MQTT / WebSocket)
- [ ] Integrate battery storage model
- [ ] Multi-objective optimisation (cost + carbon + reliability)
- [ ] React / Next.js dashboard consuming the FastAPI backend
- [ ] Deploy quantum circuit to IBM Quantum hardware via `qiskit-ibm-runtime`

---

## 📄 License
MIT — free to use, modify, and distribute.