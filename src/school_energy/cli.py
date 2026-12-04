"""Command-line entry point for generating inputs and running scenarios."""

import argparse
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .config import load_config
from .data import generate_demo, read_buildings, read_community, write_community
from .scenarios import SolverOptions, solve_scenarios


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="school-energy", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name, description in (
        ("demo", "Write reproducible example input CSV files."),
        ("solve", "Solve the four reference scenarios and write results."),
    ):
        command = commands.add_parser(name, help=description, description=description)
        command.add_argument("--config", type=Path, help="Override default assumptions with a TOML file.")
        command.add_argument("--output", type=Path, required=True, help="New directory for generated files.")
        demo = command.add_argument_group("Synthetic data options")
        demo.add_argument("--schools", type=int, help="Number of schools (default: 6).")
        demo.add_argument("--hours", type=int, help="Number of one-hour intervals (default: 24).")
        demo.add_argument("--seed", type=int, help="Generator random seed (default: 42).")
        demo.add_argument("--g21-schools", type=int, help="Assign G21 to the smallest kVA estimates (default: up to 4).")
        demo.add_argument("--buildings", type=Path, help="Optional building parameters to apply to synthetic profiles.")
    solve = commands.choices["solve"]
    solve.add_argument("--input", type=Path, help="Directory containing schools.csv and profiles.csv.")
    solve.add_argument("--pareto-points", type=int, default=0, help="Number of additional weights between 0 and 1.")
    solve.add_argument("--time-limit", type=float, default=300, help="Solver time limit in seconds per scenario.")
    solve.add_argument("--mip-gap", type=float, default=0.02, help="Relative MIP gap (default: 0.02).")
    solve.add_argument("--tee", action="store_true", help="Print the HiGHS log.")
    solve.add_argument("--plots", action="store_true", help="Write PNG charts. Requires the plots extra.")
    return root


def get_data(args, config):
    demo_args = (args.schools, args.hours, args.seed, args.g21_schools, args.buildings)
    if getattr(args, "input", None) is not None:
        if any(value is not None for value in demo_args):
            raise ValueError("--input already defines the schools and hours and cannot be combined with synthetic data options.")
        return read_community(args.input), {"source": "csv"}
    count = 6 if args.schools is None else args.schools
    hours = 24 if args.hours is None else args.hours
    seed = 42 if args.seed is None else args.seed
    g21_count = min(4, max(0, count - 1)) if args.g21_schools is None else args.g21_schools
    buildings = read_buildings(args.buildings) if args.buildings else None
    data = generate_demo(count, hours, seed, g21_count, buildings, config.operation.outdoor_co2_ppm)
    return data, {"source": "synthetic", "seed": seed, "building_overrides": len(buildings) if buildings is not None else 0}


def write_results(destination, data, config, options, inputs, runs, pareto, plots):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".school-energy-", dir=destination.parent) as temp:
        output = Path(temp) / "results"
        output.mkdir()
        kpis = pd.DataFrame([run.kpis for run in runs.values()]).set_index("scenario")
        kpis.to_csv(output / "community_kpis.csv")
        runs["EC_multi"].bills.to_csv(output / "cost_allocation.csv")
        data.schools.to_csv(output / "school_metadata.csv")
        for name, dispatch in runs.items():
            dispatch.school.to_csv(output / f"{name}_schools.csv")
            dispatch.community.to_csv(output / f"{name}_community.csv")
        if pareto:
            pd.DataFrame(pareto).set_index("scenario").to_csv(output / "pareto_community.csv")
        if plots:
            from .plots import save_plots
            save_plots(output, kpis, runs["EC_multi"].community, pareto)

        manifest = {
            "inputs": inputs, "hours": data.hours, "schools": len(data.schools),
            "config": asdict(config), "solver_options": asdict(options),
            "versions": {package: version(package) for package in (
                "school-energy-optimization", "pyomo", "highspy", "numpy", "pandas",
            )},
        }
        (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if destination.exists():
            raise FileExistsError(f"Output directory already exists: {destination}")
        output.rename(destination)
    return kpis


def main(argv: list[str] | None = None) -> int:
    root = parser()
    args = root.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(f"Output directory already exists: {args.output}")
        config = load_config(args.config)
        data, inputs = get_data(args, config)
        if args.command == "demo":
            write_community(data, args.output)
        else:
            if args.plots:
                try:
                    version("matplotlib")
                except PackageNotFoundError as error:
                    raise ValueError("Install the plots extra with python -m pip install '.[plots]'.") from error
            options = SolverOptions(args.time_limit, args.mip_gap, args.tee)
            runs, pareto = solve_scenarios(data, config, options, args.pareto_points)
            kpis = write_results(args.output, data, config, options, inputs, runs, pareto, args.plots)
            print(kpis[["bill_eur", "grid_emissions_kgco2", "peak_kw", "unserved_kwh", "solution_status"]].round(2).to_string())
    except (ValueError, OSError, RuntimeError) as error:
        root.error(str(error))
    print(f"Files written to {args.output}")
    return 0
