"""Optional charts written through a headless Matplotlib backend."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def save_plots(output: Path, kpis, dispatch, pareto) -> None:
    figure = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    if pareto:
        axes.scatter([row["grid_emissions_kgco2"] for row in pareto], [row["bill_eur"] for row in pareto],
                     label="Weighted sweep", color="#6e757f", alpha=0.7)
    for name, row in kpis.iterrows():
        axes.scatter(row["grid_emissions_kgco2"], row["bill_eur"], label=name)
    axes.set(title="Electricity bill and grid emissions", xlabel="Grid emissions (kg CO₂)", ylabel="Bill (€)")
    axes.legend(fontsize="small")
    axes.grid(alpha=0.18)
    figure.savefig(output / "scenarios.png", dpi=160)

    figure = Figure(figsize=(9, 6), layout="constrained")
    FigureCanvasAgg(figure)
    power, energy = figure.subplots(nrows=2, sharex=True)
    boundary = list(dispatch.index) + [dispatch.index[-1] + 1]
    for field, label in (
        ("load_kw", "School load"), ("grid_import_kw", "Grid import"), ("grid_export_kw", "Grid export"),
        ("pv_kw", "PV available"), ("battery_charge_kw", "Battery charge"), ("battery_discharge_kw", "Battery discharge"),
    ):
        power.stairs(dispatch[field], boundary, baseline=None, label=label)
    power.set(title="EC_multi dispatch", ylabel="Power (kW)")
    power.legend(fontsize="small", ncols=2)
    soc = list(dispatch["battery_soc_start_kwh"]) + [dispatch["battery_soc_end_kwh"].iloc[-1]]
    energy.plot(boundary, soc, color="#067c73")
    energy.set(xlabel="Hour", ylabel="Battery SOC (kWh)")
    for axes in (power, energy):
        axes.grid(alpha=0.18)
    figure.savefig(output / "dispatch.png", dpi=160)
