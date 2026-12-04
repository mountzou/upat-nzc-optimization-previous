# School energy community optimization

Schedule heating, lighting, ventilation, PV and shared battery dispatch for a school energy community. The Python package builds an hourly mixed-integer linear program in Pyomo and solves it with HiGHS. It includes a reproducible synthetic case and accepts your own school and time-series CSVs.

The four standard scenarios compare cost-oriented operation, emissions-oriented operation, a weighted cost and emissions objective, and cost-oriented operation without a battery. Each includes the configured comfort and feasibility penalties.

## Quick start

From the repository root, use Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
school-energy solve --output results/demo
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The command also works as `python -m school_energy`. The default case models six synthetic schools for 24 hours with seed 42. Each run takes a new output directory.

Run the 55-school setup and include five additional cost and emissions weights.

```bash
school-energy solve --schools 55 --g21-schools 4 --hours 24 \
  --config examples/kalamata.toml --pareto-points 5 --output results/kalamata
```

For PNG charts, install `python -m pip install ".[plots]"` and pass `--plots` to `solve`. Use `school-energy solve --help` for the seed, solver time limit, MIP gap and other options.

## Run with your data

Generate CSV templates, then replace the demo rows with your own inputs.

```bash
school-energy demo --schools 6 --output demo-input
school-energy solve --input demo-input --config examples/kalamata.toml --output results/csv
```

The two inputs are `schools.csv` (one row per school) and `profiles.csv` (one row per school and hour). Provide the tariff assignment in `schools.csv`. The input contract and units are in [Input data](docs/inputs.md).

To combine your building parameters with synthetic time series, pass `--buildings examples/buildings.csv` to either command. The included row is illustrative. For measured or forecast loads, weather and occupancy, use the hourly CSV workflow.

## Results

| File | Contents |
| --- | --- |
| `community_kpis.csv` | Bill, emissions, grid peak, PV, battery, comfort, unmet load and solver status by scenario |
| `EC_*_schools.csv` | Hourly dispatch, device settings, indoor temperature and indoor CO₂ for each school |
| `EC_*_community.csv` | Hourly community grid and battery dispatch with start and end state of charge |
| `cost_allocation.csv` | Import costs, export credits, fixed fees, allocated demand charges and the total bill for each school in `EC_multi` |
| `school_metadata.csv`, `run.json` | School settings and run configuration, including solver and package versions |
| `pareto_community.csv` | Optional weighted sweep summary |
| `scenarios.png`, `dispatch.png` | Optional scenario comparison and multi-objective dispatch charts |

HiGHS may return a feasible schedule at the time limit. Check `solution_status`, `termination` and `objective_bound` before comparing scenarios. A scenario without a feasible schedule fails the run. Check unmet load and comfort violations in the outputs because the model allows penalized slack.

## Model and development

[Model formulation](docs/model.md) describes the equations, source notebook differences, and assumptions behind the reported figures. The Γ21/Γ22 settings represent the study tariff assumptions and require contract-specific inputs for billing use.

The installable package is in `src/school_energy/`. `data.py` prepares inputs, `model.py` builds the MILP, `scenarios.py` invokes HiGHS, and `reporting.py` calculates billing and operational metrics. Run the tests after installation.

```bash
python -m unittest discover -s tests -v
```
