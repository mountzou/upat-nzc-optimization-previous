"""Extract a solved dispatch and calculate bills from physical meter flows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .config import Config, Tariff
from .data import CommunityData


@dataclass
class Dispatch:
    school: pd.DataFrame
    community: pd.DataFrame
    bills: pd.DataFrame
    kpis: dict


def utilization_charge(peak: float, energy: float, hours: int, tariff: Tariff) -> tuple[float, bool, float]:
    if peak <= 1e-8:
        return 0.0, False, 0.0
    sf = energy / (hours * peak)
    # Treat differences below solver numerical precision as equality.
    low = sf < tariff.g22_sf_threshold - 1e-8
    charge = tariff.g22_demand_eur_kw_month * peak * (1 + low) * hours / (24 * 30)
    return sf, low, charge


def extract_dispatch(model: pyo.ConcreteModel, data: CommunityData, config: Config) -> Dispatch:
    metadata = data.schools
    school_columns = {
        "grid_import_kw": "school_import", "grid_export_kw": "school_export",
        "pv_curtailed_kw": "curtailment", "unserved_kw": "unserved", "load_kw": "demand",
        "battery_charge_kw": "to_battery", "battery_discharge_kw": "from_battery",
        "hvac_fraction": "hvac", "lighting_fraction": "lighting", "fan_fraction": "ventilation",
    }
    value = pyo.value
    dispatch = pd.DataFrame(
        {
            column: [value(getattr(model, component)[s, t]) for s, t in data.profiles.index]
            for column, component in school_columns.items()
        },
        index=data.profiles.index,
    )
    dispatch["indoor_temp_c_end"] = [value(model.temperature[s, t + 1]) for s, t in dispatch.index]
    dispatch["indoor_co2_ppm_end"] = [value(model.indoor_co2[s, t + 1]) for s, t in dispatch.index]
    profiles = data.profiles
    for field in ("pv_kw", "base_kw", "setpoint_c", "occupancy", "co2_limit_ppm"):
        dispatch[field] = profiles[field]
    for out, fraction, capacity in (
        ("hvac_kw", "hvac_fraction", "hvac_kw"),
        ("lighting_kw", "lighting_fraction", "lighting_kw"),
        ("fan_kw", "fan_fraction", "fan_kw"),
    ):
        dispatch[out] = dispatch[fraction].mul(metadata[capacity], level="school_id")
    dispatch["temperature_deviation_c"] = (dispatch["indoor_temp_c_end"] - dispatch["setpoint_c"]).abs()
    dispatch["temperature_band_excess_c"] = (
        dispatch["temperature_deviation_c"] - config.operation.temperature_band_c
    ).clip(lower=0)
    dispatch["co2_limit_excess_ppm"] = (dispatch["indoor_co2_ppm_end"] - dispatch["co2_limit_ppm"]).clip(lower=0)

    hourly_fields = [
        "grid_import_kw", "grid_export_kw", "pv_kw", "pv_curtailed_kw", "load_kw",
        "unserved_kw", "battery_charge_kw", "battery_discharge_kw",
    ]
    community = dispatch[hourly_fields].groupby(level="hour").sum()
    community["battery_soc_start_kwh"] = [value(model.soc[t]) for t in model.T]
    community["battery_soc_end_kwh"] = [value(model.soc[t + 1]) for t in model.T]

    tariff = config.tariff
    dispatch["import_eur"] = dispatch["grid_import_kw"].mul(metadata["tariff"].map(tariff.import_rate), level="school_id")
    dispatch["export_revenue_eur"] = dispatch["grid_export_kw"] * profiles["dam_eur_kwh"] * tariff.export_dam_factor
    dispatch["grid_emissions_kgco2"] = dispatch["grid_import_kw"] * profiles["grid_kgco2_kwh"]
    bills = dispatch.groupby(level="school_id")[["import_eur", "export_revenue_eur", "grid_emissions_kgco2"]].sum()
    bills["tariff"] = metadata["tariff"]
    bills["fixed_eur"] = bills["tariff"].map(tariff.fixed_charge) * data.hours / (24 * 30)
    bills["demand_eur"] = 0.0

    g22_ids = metadata.index[metadata["tariff"].eq("G22")]
    g22_peak, g22_energy, sf, low, fee = 0.0, 0.0, 0.0, False, 0.0
    if len(g22_ids):
        hourly = dispatch["grid_import_kw"].unstack("school_id")[g22_ids]
        g22_import = hourly.sum(axis=1)
        demand_meter = g22_import if tariff.demand_peak_scope == "g22_aggregate" else community["grid_import_kw"]
        g22_peak, g22_energy = float(demand_meter.max()), float(g22_import.sum())
        sf, low, fee = utilization_charge(g22_peak, g22_energy, data.hours, tariff)
        weights = hourly.loc[demand_meter.idxmax()].clip(lower=0)
        if weights.sum() <= 1e-8:
            weights = hourly.sum().clip(lower=0)
        bills.loc[g22_ids, "demand_eur"] = fee * (weights / weights.sum() if weights.sum() > 1e-8 else 1 / len(g22_ids))
    bills["total_eur"] = bills["import_eur"] + bills["fixed_eur"] + bills["demand_eur"] - bills["export_revenue_eur"]

    occupied = dispatch["occupancy"].ge(0.3)
    kpis = {
        "bill_eur": float(bills["total_eur"].sum()),
        "g21_bill_eur": float(bills.loc[bills["tariff"].eq("G21"), "total_eur"].sum()),
        "g22_bill_eur": float(bills.loc[bills["tariff"].eq("G22"), "total_eur"].sum()),
        "fixed_eur": float(bills["fixed_eur"].sum()),
        "demand_eur": fee,
        "export_revenue_eur": float(bills["export_revenue_eur"].sum()),
        "grid_emissions_kgco2": float(bills["grid_emissions_kgco2"].sum()),
        "peak_kw": float(community["grid_import_kw"].max()),
        "g22_demand_peak_kw": g22_peak,
        "g22_import_kwh": g22_energy,
        "g22_utilization": sf,
        "g22_low_utilization": low,
        "grid_import_kwh": float(community["grid_import_kw"].sum()),
        "grid_export_kwh": float(community["grid_export_kw"].sum()),
        "load_kwh": float(community["load_kw"].sum()),
        "pv_available_kwh": float(community["pv_kw"].sum()),
        "pv_curtailed_kwh": float(community["pv_curtailed_kw"].sum()),
        "unserved_kwh": float(community["unserved_kw"].sum()),
        "battery_charge_kwh": float(community["battery_charge_kw"].sum()),
        "battery_discharge_kwh": float(community["battery_discharge_kw"].sum()),
        "battery_end_kwh": float(community["battery_soc_end_kwh"].iloc[-1]),
        "temperature_deviation_c_hours": float(dispatch["temperature_deviation_c"].sum()),
        "temperature_band_excess_c_hours": float(dispatch["temperature_band_excess_c"].sum()),
        "occupied_co2_peak_ppm": float(dispatch.loc[occupied, "indoor_co2_ppm_end"].max()) if occupied.any() else np.nan,
        "occupied_co2_violations_school_hours": int((occupied & dispatch["co2_limit_excess_ppm"].gt(1e-6)).sum()),
    }
    operation = config.operation
    penalties = (
        operation.discomfort_weight * kpis["temperature_deviation_c_hours"]
        + operation.unserved_penalty * kpis["unserved_kwh"]
        + operation.temperature_slack_penalty * kpis["temperature_band_excess_c_hours"]
        + operation.co2_slack_penalty * dispatch["co2_limit_excess_ppm"].sum()
    )
    kpis["cost_objective_score"] = float(
        kpis["bill_eur"] + operation.community_peak_weight * kpis["peak_kw"] + penalties
    )
    kpis["co2_objective_score"] = float(operation.emissions_weight * kpis["grid_emissions_kgco2"] + penalties)
    return Dispatch(dispatch, community, bills, kpis)
