"""
models/grid_topology.py
========================
Defines the power-grid graph (nodes = buses / substations,
edges = transmission lines) using NetworkX.

The topology used here represents a simplified regional grid:
  • 1  main power plant (source)
  • 6  regional substations
  • 12 local distribution nodes (neighbourhoods / industrial zones)
  • Transmission lines with capacity limits

This is the *structural* model — it doesn't do optimisation;
that lives in models/optimizer.py.
"""

import networkx as nx
import numpy as np
from typing import Dict, Any, List, Tuple
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.config import GRID_CONFIG


class GridTopology:
    """
    Represents the smart-grid as a weighted directed graph.

    Attributes
    ----------
    graph : nx.DiGraph
        The underlying NetworkX directed graph.
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self._build()

    # ── construction ─────────────────────────────────────────────────────────

    def _build(self):
        """Wire up the default regional grid topology."""
        sub_cap   = GRID_CONFIG["substation_capacity_mw"]
        local_cap = GRID_CONFIG["local_node_capacity_mw"]
        tx_cap    = GRID_CONFIG["max_transmission_mw"]

        # ── Node 0: Main Power Plant ─────────────────────────────────────────
        self.graph.add_node(0, label="Main Power Plant",
                            node_type="source",
                            capacity_mw=10_000,
                            load_mw=0.0)

        # ── Nodes 1-6: Regional Substations ──────────────────────────────────
        substation_labels = [
            "North Substation", "East Substation", "South Substation",
            "West Substation",  "Central Substation", "Coastal Substation",
        ]
        for i, label in enumerate(substation_labels, start=1):
            self.graph.add_node(i, label=label,
                                node_type="substation",
                                capacity_mw=sub_cap,
                                load_mw=0.0)

        # ── Nodes 7-18: Local Distribution Nodes ─────────────────────────────
        local_labels = [
            "Industrial Zone A", "Residential East",   "Residential West",
            "Commercial Hub",    "Hospital District",  "University Campus",
            "Industrial Zone B", "Suburban North",     "Suburban South",
            "Airport Zone",      "Port District",      "Tech Park",
        ]
        for i, label in enumerate(local_labels, start=7):
            self.graph.add_node(i, label=label,
                                node_type="local",
                                capacity_mw=local_cap,
                                load_mw=0.0)

        # ── Transmission lines (bidirectional pairs) ─────────────────────────
        # Format: (from, to, capacity_mw, distance_km)
        edges: List[Tuple[int, int, float, float]] = [
            # Power plant → substations
            (0, 1, tx_cap, 50),  (0, 2, tx_cap, 60),
            (0, 3, tx_cap, 55),  (0, 4, tx_cap, 45),
            (0, 5, tx_cap, 70),  (0, 6, tx_cap, 80),
            # Substations → local nodes
            (1, 7,  150, 15),  (1, 8,  150, 12),
            (2, 8,  150, 10),  (2, 9,  150, 18),
            (3, 10, 150, 14),  (3, 11, 150, 20),
            (4, 12, 150, 16),  (4, 13, 150, 11),
            (5, 14, 150, 13),  (5, 15, 150, 17),
            (6, 16, 150, 22),  (6, 18, 150, 25),
            # Sub ↔ sub interconnects (ring topology for resilience)
            (1, 2,  200, 30),  (2, 3,  200, 28),
            (3, 4,  200, 32),  (4, 5,  200, 25),
            (5, 6,  200, 35),  (6, 1,  200, 40),
            # Local cross-connects (allow re-routing)
            (7,  9,  80, 8),   (8,  10, 80, 9),
            (11, 13, 80, 7),   (14, 16, 80, 6),
        ]

        for u, v, cap, dist in edges:
            loss_rate = GRID_CONFIG["transmission_loss_pct"] * (dist / 50)
            self.graph.add_edge(u, v, capacity_mw=cap,
                                flow_mw=0.0,
                                distance_km=dist,
                                loss_rate=loss_rate)
            # Make it bidirectional
            self.graph.add_edge(v, u, capacity_mw=cap,
                                flow_mw=0.0,
                                distance_km=dist,
                                loss_rate=loss_rate)

    # ── state helpers ─────────────────────────────────────────────────────────

    def reset_flows(self):
        """Zero out all node loads and edge flows."""
        for n in self.graph.nodes:
            self.graph.nodes[n]["load_mw"] = 0.0
        for u, v in self.graph.edges:
            self.graph.edges[u, v]["flow_mw"] = 0.0

    def set_node_loads(self, load_dict: Dict[int, float]):
        """
        Assign loads to local nodes.

        Parameters
        ----------
        load_dict : {node_id: load_mw}
        """
        for node_id, load in load_dict.items():
            if node_id in self.graph.nodes:
                self.graph.nodes[node_id]["load_mw"] = float(load)

    def get_state_dict(self) -> Dict[str, Any]:
        """Serialise the current grid state to a plain dict (JSON-safe)."""
        nodes = []
        for nid, data in self.graph.nodes(data=True):
            load     = data.get("load_mw", 0.0)
            capacity = data.get("capacity_mw", 1.0)
            nodes.append({
                "id"          : nid,
                "label"       : data.get("label", str(nid)),
                "node_type"   : data.get("node_type", "unknown"),
                "capacity_mw" : capacity,
                "load_mw"     : round(load, 2),
                "utilisation" : round(load / capacity, 4) if capacity else 0,
                "overloaded"  : load > capacity,
            })

        edges = []
        seen  = set()
        for u, v, data in self.graph.edges(data=True):
            key = tuple(sorted((u, v)))
            if key in seen:
                continue
            seen.add(key)
            flow     = data.get("flow_mw", 0.0)
            capacity = data.get("capacity_mw", 1.0)
            edges.append({
                "source"      : u,
                "target"      : v,
                "capacity_mw" : capacity,
                "flow_mw"     : round(flow, 2),
                "utilisation" : round(flow / capacity, 4) if capacity else 0,
                "overloaded"  : flow > capacity,
                "distance_km" : data.get("distance_km", 0),
                "loss_rate"   : round(data.get("loss_rate", 0), 5),
            })

        return {"nodes": nodes, "edges": edges}

    # ── graph analysis helpers ────────────────────────────────────────────────

    def nodes_of_type(self, node_type: str) -> List[int]:
        return [n for n, d in self.graph.nodes(data=True)
                if d.get("node_type") == node_type]

    def shortest_path(self, source: int, target: int) -> List[int]:
        try:
            return nx.shortest_path(self.graph, source=source, target=target)
        except nx.NetworkXNoPath:
            return []

    def total_transmission_loss(self) -> float:
        """Sum of (flow × loss_rate) across all edges (MW lost)."""
        total = 0.0
        for u, v, data in self.graph.edges(data=True):
            total += data.get("flow_mw", 0) * data.get("loss_rate", 0)
        return round(total, 2)