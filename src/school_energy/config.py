"""Editable tariff, operation and battery assumptions."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Tariff:
    g21_base_eur_kwh: float = 0.115
    g22_base_eur_kwh: float = 0.110
    g21_fixed_eur_month: float = 3.50
    g22_fixed_eur_month: float = 12.00
    g22_demand_eur_kw_month: float = 2.20
    g22_sf_threshold: float = 0.20
    demand_peak_scope: str = "g22_aggregate"
    network_eur_kwh: float = 0.042
    renewables_eur_kwh: float = 0.025
    other_eur_kwh: float = 0.008
    export_dam_factor: float = 0.95
    fluctuation_factor: float = 1.16
    dam_lower_eur_kwh: float = 0.085
    dam_upper_eur_kwh: float = 0.095
    dam_previous_month_eur_kwh: float = 0.092
    dam_two_months_ago_eur_kwh: float = 0.088

    @property
    def fluctuation(self) -> float:
        dam = self.dam_previous_month_eur_kwh
        if self.dam_lower_eur_kwh <= dam <= self.dam_upper_eur_kwh:
            return 0.0
        bound = min(max(dam, self.dam_lower_eur_kwh), self.dam_upper_eur_kwh)
        return self.fluctuation_factor * (dam - bound + dam - self.dam_two_months_ago_eur_kwh)

    def import_rate(self, tariff: str) -> float:
        base = self.g21_base_eur_kwh if tariff == "G21" else self.g22_base_eur_kwh
        return base + self.fluctuation + self.network_eur_kwh + self.renewables_eur_kwh + self.other_eur_kwh

    def fixed_charge(self, tariff: str) -> float:
        return self.g21_fixed_eur_month if tariff == "G21" else self.g22_fixed_eur_month


@dataclass(frozen=True)
class Battery:
    minimum_kwh: float = 50
    maximum_kwh: float = 500
    initial_kwh: float = 250
    power_kw: float = 150
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95


@dataclass(frozen=True)
class Operation:
    import_limit_kw: float = 2000
    export_limit_kw: float = 1500
    temperature_band_c: float = 2
    outdoor_co2_ppm: float = 420
    fan_removal_ppm_h: float = 600
    hvac_ramp_per_hour: float = 0.5
    lighting_min_partial: float = 0.40
    lighting_min_full: float = 0.65
    discomfort_weight: float = 5
    community_peak_weight: float = 0.5
    emissions_weight: float = 0.30
    unserved_penalty: float = 20_000
    temperature_slack_penalty: float = 50
    co2_slack_penalty: float = 0.25


@dataclass(frozen=True)
class Config:
    tariff: Tariff = Tariff()
    battery: Battery = Battery()
    operation: Operation = Operation()


def load_config(path: Path | None = None) -> Config:
    """Load TOML overrides. Invalid keys and out-of-range values are errors."""
    values = {}
    if path:
        with path.open("rb") as file:
            values = tomllib.load(file)
    sections = {"tariff": Tariff, "battery": Battery, "operation": Operation}
    if unknown := values.keys() - sections.keys():
        raise ValueError(f"Unknown configuration section(s): {', '.join(sorted(unknown))}")
    parsed = {}
    for section, cls in sections.items():
        overrides = values.get(section, {})
        if not isinstance(overrides, dict):
            raise ValueError(f"[{section}] must be a TOML table.")
        known = {field.name for field in fields(cls)}
        if unknown := overrides.keys() - known:
            raise ValueError(f"Unknown option(s) in [{section}]: {', '.join(sorted(unknown))}")
        for key, value in overrides.items():
            if key == "demand_peak_scope":
                if value not in ("g22_aggregate", "community"):
                    raise ValueError("demand_peak_scope must be g22_aggregate or community.")
            elif type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"{section}.{key} must be a finite number.")
            elif value < 0 and not key.startswith("dam_"):
                raise ValueError(f"{section}.{key} must be nonnegative.")
        parsed[section] = cls(**overrides)

    config = Config(**parsed)
    tariff, battery, operation = config.tariff, config.battery, config.operation
    if tariff.dam_lower_eur_kwh > tariff.dam_upper_eur_kwh or tariff.g22_sf_threshold > 1:
        raise ValueError("Tariff requires ordered DAM bounds and a utilization threshold in [0, 1].")
    if not battery.minimum_kwh <= battery.initial_kwh <= battery.maximum_kwh:
        raise ValueError("Battery requires minimum_kwh <= initial_kwh <= maximum_kwh.")
    if not all(0 < efficiency <= 1 for efficiency in (battery.charge_efficiency, battery.discharge_efficiency)):
        raise ValueError("Battery efficiencies must be in (0, 1].")
    if not 0 <= operation.lighting_min_partial <= operation.lighting_min_full <= 1:
        raise ValueError("Lighting minima must be ordered in [0, 1].")
    if operation.import_limit_kw <= 0 or operation.hvac_ramp_per_hour > 1:
        raise ValueError("Grid import capacity must be positive and the HVAC ramp must be in [0, 1].")
    return config
