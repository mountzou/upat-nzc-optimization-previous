# Optimization model

The model chooses hourly electric dispatch and building controls for schools $s$ and hourly intervals $t=0,\ldots,H-1$. Temperature, indoor CO₂ and battery energy have $H+1$ boundary states. All flows are in kW. Multiplication by the one-hour interval gives kWh.

## Dispatch and battery

For school $s$ in hour $t$ the power balance is

$$
P^{imp}_{s,t}+PV_{s,t}+P^{dis}_{s,t}+U_{s,t}
=P^{load}_{s,t}+P^{exp}_{s,t}+P^{curt}_{s,t}+P^{ch}_{s,t}.
$$

$P^{load}$ is base demand plus electric power from heating, lighting and fans. Device controls are continuous fractions between 0 and 1. Lighting minima depend on occupancy, heating and lighting are off during zero occupancy, and heating has a ramp limit across consecutive intervals. PV curtailment is bounded by PV availability. The unmet-load variable $U$ is bounded by base load and carries a penalty.

A community meter binary chooses either net import or net export mode for each hour. All school imports and exports are nonnegative and sum to their respective meter flow, so this also rules out simultaneous school imports and exports. The shared battery receives the sum of school charge flows and supplies the sum of school discharge flows. Charging can draw on PV and on metered grid imports. The model uses a single meter without feeder-level flows.

$$
SOC_{t+1}=SOC_t+\eta_{ch}\sum_s P^{ch}_{s,t}-\frac{\sum_s P^{dis}_{s,t}}{\eta_{dis}}.
$$

A battery mode binary prevents charging and discharging in the same interval. The battery has a fixed initial state, a power cap, state-of-charge bounds and a final state at least as high as its initial state. The no-battery scenario sets all battery flows and states to zero.

## Heating and indoor CO₂

The single-zone heating model uses a first-order RC balance in which the interval's inputs and controls are held constant. With whole-building heat loss $U_{env}$, thermal capacitance $C_{th}$, and one-hour interval, $a=\exp(-U_{env}/C_{th})$.

$$
T_{t+1}=aT_t+(1-a)T^{out}_t+\frac{1-a}{U_{env}}\eta_{HVAC}P^{HVAC}_t.
$$

For zero heat loss, the last coefficient is $1/C_{th}$. The absolute deviation from setpoint contributes to discomfort. A separate penalty applies to deviations beyond the configurable comfort band.

For indoor CO₂, the balance adds generation per person, relaxes a fraction of the indoor–outdoor difference, and subtracts a configured linear removal term proportional to the fan setting.

$$
CO_{2,t+1}=CO_{2,t}+r_t N_t-a^{air}_t(CO_{2,t}-CO_2^{out})-R_{fan}v_t.
$$

Comfort and the indoor CO₂ ceiling are evaluated at the end of each interval. Indoor CO₂ cannot fall below the lower of the initial and outdoor concentrations. The heating and IAQ models are simplified, single-zone models and need calibration for operational predictions.

## Tariff and emissions

The bill adds school imports at the Γ21 or Γ22 rate and prorated fixed fees, and deducts exports at the hourly day-ahead price times the export factor. The import rate is the configured supply rate plus the case study's regulated charges and monthly fluctuation adjustment.

The Γ22 demand peak defaults to the maximum hourly aggregate Γ22 import. With `demand_peak_scope = "community"`, it uses the full community peak and keeps Γ22 import energy in the numerator. The modeled utilization factor is $SF=E_{22}/(H\,P_{peak})$. The charge is the monthly demand rate times $P_{peak}H/(24\times30)$, doubled when $SF$ is below the configured threshold. The MILP encodes the two utilization regimes with a binary and linear bounds. Equality permits the regular rate. A zero peak incurs zero demand charge.

Reports calculate charges on observed schedule peaks and allocate the community Γ22 fee to Γ22 schools by their import contribution at the demand-peak hour. The allocation falls back to Γ22 energy shares and then to equal shares when those peak and energy contributions are zero. The charge proration represents the modeled horizon. Use tariff values and period assumptions appropriate to the intended case.

Grid emissions are imported kWh times the corresponding grid emissions factor, with zero avoided-emissions credit for exports. Indoor CO₂ concentrations are tracked separately in ppm.

## Scenarios and weighting

Let $B$ be the bill, $E$ grid emissions, $P$ the sum of discomfort and slack penalties, and $P_{comm}$ the community import peak.

| Scenario | Minimized objective |
| --- | --- |
| `EC_cost` | $J_{cost}=B+w_{peak}P_{comm}+P$ |
| `EC_co2` | $J_{co2}=w_{emissions}E+P$ |
| `EC_multi` | Equal-weight sum of normalized $J_{cost}$ and $J_{co2}$ |
| `EC_nobatt` | $J_{cost}$ with zero battery capacity |

The two reference schedules provide the minimum and maximum observed value of each full objective. The weighted runs subtract that minimum and divide by the span. A near-zero span uses a scale of one. A sweep samples the same weighted objective from zero to one CO₂ weight. It shows the schedules found across the selected weights. With integer decisions, some non-dominated schedules can lie outside the solutions found by a weighted sum. Because comfort and peak enter the objectives, the sweep can also include points dominated on bill and emissions alone.

## Relationship to the Colab notebooks

- `Kalamata V4-single school` and `kalamata energy community v2` provide the single-school controls and the multi-school dispatch structure. The package uses the same model entry point at either scale.
- `Kalamata with Pricing` and the accompanying integrated Python script supply the Γ22 aggregate peak and explicit low-utilization charge in the objective.
- `Kalamata with Pricing v2` adds conversion from building parameters to model inputs. The package accepts that kind of data in a separate CSV and ships an illustrative school. It applies the integrated tariff treatment to that workflow.

The package accounts for battery charging in the meter and school balances, advances the states through every hour, and uses the electrical equipment capacity in the heating balance. It divides per-student CO₂ generation by the full zone volume and normalizes complete cost and emissions objectives. These modeling changes and the synthetic input set can produce different schedules and bills from the saved notebook outputs.
