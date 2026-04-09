"""
data/grid_data_simulator.py
============================
Generates realistic synthetic smart-grid data:
  • Hourly energy demand (MW) for a full year
  • Ambient temperature (°C) correlated with demand
  • Renewable supply (solar + wind) fluctuations
  • Per-node load profiles

All parameters are read from config/config.py so you can
tune the simulation without touching this file.
"""

import numpy as np
import pandas as pd
import sys
import os

# Make sure the config package is importable no matter where this file is run from
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.config import DATA_CONFIG, GRID_CONFIG


class SmartGridDataSimulator:
    """
    Simulates a year's worth of smart-grid telemetry data.

    Usage
    -----
    sim = SmartGridDataSimulator()
    df  = sim.generate()          # returns a pandas DataFrame
    """

    def __init__(self, cfg: dict = None):
        self.cfg = cfg or DATA_CONFIG
        self.rng = np.random.default_rng(self.cfg["random_seed"])

    # ── helpers ──────────────────────────────────────────────────────────────

    def _hour_of_year(self) -> np.ndarray:
        """Array of hours [0 … 8759] for one calendar year."""
        return np.arange(self.cfg["num_samples"])

    def _temperature_profile(self, hours: np.ndarray) -> np.ndarray:
        """
        Seasonal temperature curve (sinusoidal) plus small daily variation.
        Peaks in summer (~July, hour 4380) and troughs in winter.
        """
        t_mean = (self.cfg["temp_max_c"] + self.cfg["temp_min_c"]) / 2
        t_amp  = (self.cfg["temp_max_c"] - self.cfg["temp_min_c"]) / 2

        # Annual cycle  (phase -π/2 → peak at mid-year)
        seasonal  = t_amp * np.sin(2 * np.pi * hours / 8760 - np.pi / 2) + t_mean
        # Daily cycle  (±3 °C, peaks at 14:00)
        daily     = 3.0 * np.sin(2 * np.pi * (hours % 24) / 24 - np.pi / 3)
        noise     = self.rng.normal(0, 1.5, size=len(hours))

        return np.clip(seasonal + daily + noise,
                       self.cfg["temp_min_c"], self.cfg["temp_max_c"])

    def _demand_profile(self, hours: np.ndarray,
                        temperature: np.ndarray) -> np.ndarray:
        """
        Demand model:
          1. Daily pattern  – two peaks (morning ramp ~8h, evening peak ~19h)
          2. Weekly pattern – weekends are ~15 % lower
          3. Temperature effect – AC load in summer, heating in winter
          4. Gaussian noise
        """
        base  = self.cfg["base_demand_mw"]
        peak  = self.cfg["peak_demand_mw"]
        hour_of_day  = hours % 24
        day_of_week  = (hours // 24) % 7          # 0=Mon … 6=Sun

        # --- daily shape (normalised 0→1) ---
        morning_peak = np.exp(-0.5 * ((hour_of_day - 8)  / 2.5) ** 2)  # ~8 h
        evening_peak = np.exp(-0.5 * ((hour_of_day - 19) / 2.0) ** 2)  # ~19 h
        night_trough = 0.35 * np.exp(-0.5 * ((hour_of_day - 3) / 3.0) ** 2)
        daily_shape  = 0.55 * morning_peak + 0.65 * evening_peak + night_trough
        daily_shape  = (daily_shape - daily_shape.min()) / (daily_shape.max() - daily_shape.min())

        # --- scale to MW range ---
        demand = base + (peak - base) * daily_shape

        # --- weekend reduction ---
        weekend_mask = (day_of_week >= 5)
        demand[weekend_mask] *= 0.85

        # --- temperature sensitivity (HVAC load) ---
        t_ref    = 18.0          # comfortable temperature — minimal HVAC
        hvac     = 0.8 * (temperature - t_ref) ** 2 / (t_ref ** 2)
        demand  += hvac * 30     # up to ~30 MW extra at extreme temperatures

        # --- random noise ---
        noise = self.rng.normal(0, self.cfg["noise_std"], size=len(hours))
        demand += noise

        return np.clip(demand, base * 0.5, peak)

    def _solar_supply(self, hours: np.ndarray,
                      temperature: np.ndarray) -> np.ndarray:
        """
        Solar generation — zero at night, peaks at noon,
        reduced slightly on very hot days (panel efficiency drop).
        """
        hour_of_day = hours % 24
        # Daytime bell curve centred at 12:00
        solar_shape = np.maximum(
            0, np.exp(-0.5 * ((hour_of_day - 12) / 3.5) ** 2)
        )
        # Seasonal amplitude (more sun in summer)
        seasonal_amp = 0.5 + 0.5 * np.sin(2 * np.pi * hours / 8760 - np.pi / 2)
        # Heat penalty (panels lose ~0.4 %/°C above 25 °C)
        heat_penalty = np.clip(1 - 0.004 * np.maximum(0, temperature - 25), 0.8, 1.0)

        max_solar = 180  # MW installed solar capacity
        solar = max_solar * solar_shape * seasonal_amp * heat_penalty
        solar += self.rng.normal(0, 5, size=len(hours))
        return np.clip(solar, 0, max_solar)

    def _wind_supply(self, hours: np.ndarray) -> np.ndarray:
        """
        Wind generation — more intermittent (uses coloured noise).
        """
        max_wind = 120  # MW installed wind capacity
        # Base sinusoidal component (seasonal)
        base_wind = 40 + 30 * np.sin(2 * np.pi * hours / 8760 + np.pi)
        # Intermittency via random walk (AR(1))
        noise = self.rng.normal(0, 20, size=len(hours))
        for i in range(1, len(noise)):
            noise[i] = 0.7 * noise[i - 1] + 0.3 * noise[i]
        wind = base_wind + noise
        return np.clip(wind, 0, max_wind)

    def _transmission_loss(self, demand: np.ndarray) -> np.ndarray:
        """Estimate line losses as a percentage of demand."""
        loss_pct = GRID_CONFIG["transmission_loss_pct"]
        return demand * loss_pct

    # ── public API ───────────────────────────────────────────────────────────

    def generate(self) -> pd.DataFrame:
        """
        Build and return the full simulation DataFrame.

        Columns
        -------
        timestamp         : datetime64[ns]  – hourly timestamps
        hour_of_day       : int             – 0-23
        day_of_week       : int             – 0=Mon … 6=Sun
        temperature_c     : float           – ambient temp (°C)
        demand_mw         : float           – total grid demand (MW)
        solar_supply_mw   : float           – solar generation (MW)
        wind_supply_mw    : float           – wind generation (MW)
        total_supply_mw   : float           – solar + wind + conventional
        conventional_mw   : float           – conventional generation required
        transmission_loss_mw : float        – estimated line losses (MW)
        net_surplus_mw    : float           – supply − demand − losses
        """
        hours       = self._hour_of_year()
        temperature = self._temperature_profile(hours)
        demand      = self._demand_profile(hours, temperature)
        solar       = self._solar_supply(hours, temperature)
        wind        = self._wind_supply(hours)
        losses      = self._transmission_loss(demand)

        # Conventional generation fills the gap between renewables and demand
        conventional = np.maximum(0, demand + losses - solar - wind)
        total_supply = solar + wind + conventional
        net_surplus  = total_supply - demand - losses

        timestamps = pd.date_range(start="2024-01-01", periods=len(hours), freq="h")

        df = pd.DataFrame({
            "timestamp"           : timestamps,
            "hour_of_day"         : hours % 24,
            "day_of_week"         : (hours // 24) % 7,
            "temperature_c"       : temperature.round(2),
            "demand_mw"           : demand.round(2),
            "solar_supply_mw"     : solar.round(2),
            "wind_supply_mw"      : wind.round(2),
            "conventional_mw"     : conventional.round(2),
            "total_supply_mw"     : total_supply.round(2),
            "transmission_loss_mw": losses.round(2),
            "net_surplus_mw"      : net_surplus.round(2),
        })

        return df

    def generate_node_loads(self, total_demand_series: np.ndarray) -> pd.DataFrame:
        """
        Distribute total demand across individual grid nodes.
        Each node gets a base share perturbed by random load profiles.

        Returns a DataFrame with columns: timestamp, node_id, load_mw
        """
        n_nodes = GRID_CONFIG["num_local_nodes"]
        rows = []
        for t, total in enumerate(total_demand_series):
            # Random Dirichlet split so shares sum to 1
            shares = self.rng.dirichlet(np.ones(n_nodes) * 5)
            for node_id, share in enumerate(shares):
                rows.append({
                    "hour_index": t,
                    "node_id"   : node_id,
                    "load_mw"   : round(total * share, 2),
                })
        return pd.DataFrame(rows)