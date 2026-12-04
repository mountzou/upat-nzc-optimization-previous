"""Pyomo formulation for hourly school and community dispatch."""

from dataclasses import dataclass
from math import expm1

import pyomo.environ as pyo

from .config import Config
from .data import CommunityData


@dataclass(frozen=True)
class Anchors:
    """Spans of the complete objectives across the two reference schedules."""

    cost_min: float
    cost_max: float
    co2_min: float
    co2_max: float

    def normalized(self, cost, emissions):
        cost_range = self.cost_max - self.cost_min
        co2_range = self.co2_max - self.co2_min
        cost_term = (cost - self.cost_min) / (cost_range if cost_range > 1e-8 else 1)
        co2_term = (emissions - self.co2_min) / (co2_range if co2_range > 1e-8 else 1)
        return cost_term, co2_term


def build_model(
    data: CommunityData,
    config: Config,
    objective: str = "cost",
    use_battery: bool = True,
    anchors: Anchors | None = None,
    co2_weight: float = 0.5,
) -> pyo.ConcreteModel:
    """Build the MILP. Hour t controls act from state t to state t + 1."""
    if objective not in ("cost", "co2", "multi"):
        raise ValueError(f"Unknown objective: {objective}")
    if objective == "multi" and (anchors is None or not 0 <= co2_weight <= 1):
        raise ValueError("The multi objective requires anchors and a CO₂ weight in [0, 1].")

    tariff, battery, operation = config.tariff, config.battery, config.operation
    schools = data.schools.to_dict("index")
    profiles = data.profiles.to_dict("index")
    hours = data.hours
    month_fraction = hours / (24 * 30)
    g22_schools = [school for school, meta in schools.items() if meta["tariff"] == "G22"]
    max_import, max_export = operation.import_limit_kw, operation.export_limit_kw

    model = pyo.ConcreteModel("school_energy_community")
    model.S = pyo.Set(initialize=list(schools), ordered=True)
    model.T = pyo.RangeSet(0, hours - 1)
    model.states = pyo.RangeSet(0, hours)
    index = (model.S, model.T)
    positive = pyo.NonNegativeReals

    model.school_import = pyo.Var(*index, domain=positive)
    model.school_export = pyo.Var(*index, domain=positive)
    model.curtailment = pyo.Var(*index, bounds=lambda m, s, t: (0, profiles[s, t]["pv_kw"]))
    model.unserved = pyo.Var(*index, bounds=lambda m, s, t: (0, profiles[s, t]["base_kw"]))
    model.hvac = pyo.Var(*index, bounds=(0, 1))
    model.lighting = pyo.Var(*index, bounds=lambda m, s, t: (0, float(schools[s]["lighting_kw"] > 0)))
    model.ventilation = pyo.Var(*index, bounds=lambda m, s, t: (0, float(schools[s]["fan_kw"] > 0)))
    model.temperature = pyo.Var(model.S, model.states)
    model.indoor_co2 = pyo.Var(
        model.S, model.states,
        bounds=lambda m, s, t: (min(schools[s]["initial_co2_ppm"], operation.outdoor_co2_ppm), None),
    )
    model.discomfort = pyo.Var(*index, domain=positive)
    model.temp_low_slack = pyo.Var(*index, domain=positive)
    model.temp_high_slack = pyo.Var(*index, domain=positive)
    model.co2_slack = pyo.Var(*index, domain=positive)

    model.community_import = pyo.Expression(
        model.T, rule=lambda m, t: sum(m.school_import[s, t] for s in m.S),
    )
    model.community_export = pyo.Expression(
        model.T, rule=lambda m, t: sum(m.school_export[s, t] for s in m.S),
    )
    model.import_mode = pyo.Var(model.T, domain=pyo.Binary)
    model.import_cap = pyo.Constraint(model.T, rule=lambda m, t: m.community_import[t] <= max_import * m.import_mode[t])
    model.export_cap = pyo.Constraint(model.T, rule=lambda m, t: m.community_export[t] <= max_export * (1 - m.import_mode[t]))
    model.community_peak = pyo.Var(bounds=(0, max_import))
    model.peak_bound = pyo.Constraint(model.T, rule=lambda m, t: m.community_import[t] <= m.community_peak)

    power = battery.power_kw if use_battery else 0
    soc_bounds = (battery.minimum_kwh, battery.maximum_kwh) if use_battery else (0, 0)
    initial_soc = battery.initial_kwh if use_battery else 0
    model.to_battery = pyo.Var(*index, bounds=(0, power))
    model.from_battery = pyo.Var(*index, bounds=(0, power))
    model.charge = pyo.Expression(model.T, rule=lambda m, t: sum(m.to_battery[s, t] for s in m.S))
    model.discharge = pyo.Expression(model.T, rule=lambda m, t: sum(m.from_battery[s, t] for s in m.S))
    model.soc = pyo.Var(model.states, bounds=soc_bounds)
    model.soc[0].fix(initial_soc)
    if use_battery:
        model.charge_mode = pyo.Var(model.T, domain=pyo.Binary)
        model.charge_cap = pyo.Constraint(model.T, rule=lambda m, t: m.charge[t] <= power * m.charge_mode[t])
        model.discharge_cap = pyo.Constraint(model.T, rule=lambda m, t: m.discharge[t] <= power * (1 - m.charge_mode[t]))
        model.soc_balance = pyo.Constraint(
            model.T,
            rule=lambda m, t: m.soc[t + 1] == m.soc[t] + battery.charge_efficiency * m.charge[t]
            - m.discharge[t] / battery.discharge_efficiency,
        )
        model.terminal_soc = pyo.Constraint(expr=model.soc[hours] >= initial_soc)
    else:
        for t in model.states:
            model.soc[t].fix(0)

    model.demand = pyo.Expression(
        *index, rule=lambda m, s, t: profiles[s, t]["base_kw"] + schools[s]["hvac_kw"] * m.hvac[s, t]
        + schools[s]["lighting_kw"] * m.lighting[s, t] + schools[s]["fan_kw"] * m.ventilation[s, t],
    )
    model.power_balance = pyo.Constraint(
        *index, rule=lambda m, s, t: m.school_import[s, t] + profiles[s, t]["pv_kw"]
        + m.from_battery[s, t] + m.unserved[s, t] == m.demand[s, t]
        + m.school_export[s, t] + m.curtailment[s, t] + m.to_battery[s, t],
    )

    def minimum_lighting(m, s, t):
        occupancy = profiles[s, t]["occupancy"]
        if not schools[s]["lighting_kw"] or occupancy < 0.3:
            return pyo.Constraint.Skip
        minimum = operation.lighting_min_full if occupancy >= 0.8 else operation.lighting_min_partial
        return m.lighting[s, t] >= minimum

    model.light_min = pyo.Constraint(*index, rule=minimum_lighting)
    for s, t in model.S * model.T:
        if profiles[s, t]["occupancy"] == 0:
            model.hvac[s, t].fix(0)
            model.lighting[s, t].fix(0)
    model.ramp_up = pyo.Constraint(
        *index, rule=lambda m, s, t: pyo.Constraint.Skip if t == 0
        else m.hvac[s, t] - m.hvac[s, t - 1] <= operation.hvac_ramp_per_hour,
    )
    model.ramp_down = pyo.Constraint(
        *index, rule=lambda m, s, t: pyo.Constraint.Skip if t == 0
        else m.hvac[s, t - 1] - m.hvac[s, t] <= operation.hvac_ramp_per_hour,
    )

    for school, meta in schools.items():
        model.temperature[school, 0].fix(meta["initial_temp_c"])
        model.indoor_co2[school, 0].fix(meta["initial_co2_ppm"])

    def temperature_balance(m, s, t):
        row = profiles[s, t]
        loss, capacity = row["heat_loss_kw_c"], row["heat_capacity_kwh_c"]
        exchange = -expm1(-loss / capacity)
        gain = exchange / loss if loss else 1 / capacity
        heat = row["hvac_efficiency"] * schools[s]["hvac_kw"] * m.hvac[s, t]
        return m.temperature[s, t + 1] == (
            (1 - exchange) * m.temperature[s, t] + exchange * row["outdoor_temp_c"] + gain * heat
        )

    def co2_balance(m, s, t):
        row = profiles[s, t]
        ambient = operation.outdoor_co2_ppm
        return m.indoor_co2[s, t + 1] == (
            m.indoor_co2[s, t] + row["co2_rate_ppm_h_student"] * row["students_present"]
            - row["air_exchange_fraction"] * (m.indoor_co2[s, t] - ambient)
            - operation.fan_removal_ppm_h * m.ventilation[s, t]
        )

    def temp_deviation(m, s, t):
        return m.temperature[s, t + 1] - profiles[s, t]["setpoint_c"]

    model.temperature_balance = pyo.Constraint(*index, rule=temperature_balance)
    model.co2_balance = pyo.Constraint(*index, rule=co2_balance)
    model.discomfort_up = pyo.Constraint(*index, rule=lambda m, s, t: m.discomfort[s, t] >= temp_deviation(m, s, t))
    model.discomfort_down = pyo.Constraint(*index, rule=lambda m, s, t: m.discomfort[s, t] >= -temp_deviation(m, s, t))
    model.temperature_high = pyo.Constraint(
        *index, rule=lambda m, s, t: temp_deviation(m, s, t) <= operation.temperature_band_c + m.temp_high_slack[s, t],
    )
    model.temperature_low = pyo.Constraint(
        *index, rule=lambda m, s, t: -temp_deviation(m, s, t) <= operation.temperature_band_c + m.temp_low_slack[s, t],
    )
    model.air_quality = pyo.Constraint(
        *index, rule=lambda m, s, t: m.indoor_co2[s, t + 1] <= profiles[s, t]["co2_limit_ppm"] + m.co2_slack[s, t],
    )

    demand_fee = 0
    if g22_schools and tariff.g22_demand_eur_kw_month > 0:
        model.g22_import = pyo.Expression(
            model.T, rule=lambda m, t: sum(m.school_import[s, t] for s in g22_schools),
        )
        model.demand_peak = pyo.Var(bounds=(0, max_import))
        demand_meter = model.community_import if tariff.demand_peak_scope == "community" else model.g22_import
        model.demand_peak_limit = pyo.Constraint(
            model.T, rule=lambda m, t: demand_meter[t] <= m.demand_peak,
        )
        model.low_utilization = pyo.Var(domain=pyo.Binary)
        model.surcharge_peak = pyo.Var(bounds=(0, max_import))
        margin = sum(model.g22_import[t] for t in model.T) - tariff.g22_sf_threshold * hours * model.demand_peak
        energy_bound = max_import * hours
        model.utilization_lower = pyo.Constraint(expr=margin >= -energy_bound * model.low_utilization)
        model.utilization_upper = pyo.Constraint(expr=margin <= energy_bound * (1 - model.low_utilization))
        model.surcharge_peak_bound = pyo.Constraint(expr=model.surcharge_peak <= model.demand_peak)
        model.surcharge_binary_bound = pyo.Constraint(expr=model.surcharge_peak <= max_import * model.low_utilization)
        model.surcharge_lower = pyo.Constraint(
            expr=model.surcharge_peak >= model.demand_peak - max_import * (1 - model.low_utilization),
        )
        demand_fee = tariff.g22_demand_eur_kw_month * month_fraction * (model.demand_peak + model.surcharge_peak)

    energy_bill = sum(
        tariff.import_rate(schools[s]["tariff"]) * model.school_import[s, t]
        - tariff.export_dam_factor * profiles[s, t]["dam_eur_kwh"] * model.school_export[s, t]
        for s, t in model.S * model.T
    )
    fixed_charges = month_fraction * sum(tariff.fixed_charge(meta["tariff"]) for meta in schools.values())
    model.bill = pyo.Expression(expr=energy_bill + fixed_charges + demand_fee)
    model.emissions = pyo.Expression(expr=sum(
        profiles[s, t]["grid_kgco2_kwh"] * model.school_import[s, t] for s, t in model.S * model.T
    ))
    penalties = sum(
        operation.discomfort_weight * model.discomfort[s, t] + operation.unserved_penalty * model.unserved[s, t]
        + operation.temperature_slack_penalty * (model.temp_low_slack[s, t] + model.temp_high_slack[s, t])
        + operation.co2_slack_penalty * model.co2_slack[s, t]
        for s, t in model.S * model.T
    )
    cost_policy = model.bill + operation.community_peak_weight * model.community_peak + penalties
    emissions_policy = operation.emissions_weight * model.emissions + penalties
    if objective == "cost":
        target = cost_policy
    elif objective == "co2":
        target = emissions_policy
    else:
        scaled_cost, scaled_co2 = anchors.normalized(cost_policy, emissions_policy)
        target = (1 - co2_weight) * scaled_cost + co2_weight * scaled_co2
    model.objective = pyo.Objective(expr=target)
    return model
