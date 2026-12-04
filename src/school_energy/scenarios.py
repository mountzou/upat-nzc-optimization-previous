"""Solve the reference, weighted, and battery-comparison scenarios."""

from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
import pyomo.environ as pyo
from pyomo.contrib.solver.common.results import SolutionStatus
from pyomo.contrib.solver.solvers.highs import Highs

from .config import Config
from .data import CommunityData
from .model import Anchors, build_model
from .reporting import Dispatch, extract_dispatch


@dataclass(frozen=True)
class SolverOptions:
    time_limit: float = 300
    mip_gap: float = 0.02
    tee: bool = False


def solve_scenarios(
    data: CommunityData, config: Config, options: SolverOptions = SolverOptions(),
    pareto_points: int = 0,
) -> tuple[dict[str, Dispatch], list[dict]]:
    """Run four standard scenarios and optionally a weighted CO₂ sweep."""
    if not (isfinite(options.time_limit) and options.time_limit > 0 and 0 <= options.mip_gap < 1):
        raise ValueError("Provide a positive time limit and a MIP gap in [0, 1).")
    if pareto_points < 0 or pareto_points == 1:
        raise ValueError("Provide zero or at least two Pareto points.")

    def solve(name, objective, use_battery=True, anchors=None, weight=0.5):
        model = build_model(data, config, objective, use_battery, anchors, weight)
        solver = Highs()
        if not solver.available():
            raise RuntimeError("HiGHS is unavailable. Install the project dependencies including highspy.")
        start = perf_counter()
        result = solver.solve(
            model, time_limit=options.time_limit, rel_gap=options.mip_gap,
            tee=options.tee, load_solutions=False, raise_exception_on_nonoptimal_result=False,
            solver_options={"threads": 1, "random_seed": 0},
        )
        if result.solution_status not in (SolutionStatus.optimal, SolutionStatus.feasible):
            raise RuntimeError(f"{name}: HiGHS returned {result.termination_condition.name} without a feasible solution.")
        result.solution_loader.load_solution()
        dispatch = extract_dispatch(model, data, config)
        dispatch.kpis.update(
            scenario=name, termination=result.termination_condition.name, solution_status=result.solution_status.name,
            objective_value=float(pyo.value(model.objective)), objective_bound=result.objective_bound,
            solve_seconds=perf_counter() - start,
        )
        return dispatch

    runs = {"EC_cost": solve("EC_cost", "cost"), "EC_co2": solve("EC_co2", "co2")}
    cost_scores = [run.kpis["cost_objective_score"] for run in runs.values()]
    co2_scores = [run.kpis["co2_objective_score"] for run in runs.values()]
    anchors = Anchors(min(cost_scores), max(cost_scores), min(co2_scores), max(co2_scores))
    runs["EC_multi"] = solve("EC_multi", "multi", anchors=anchors)
    runs["EC_nobatt"] = solve("EC_nobatt", "cost", use_battery=False)

    pareto_rows = []
    for index, weight in enumerate(np.linspace(0, 1, pareto_points)):
        result = solve(f"pareto_{index:03d}", "multi", anchors=anchors, weight=float(weight))
        pareto_rows.append({"co2_weight": weight, **result.kpis})
    return runs, pareto_rows
