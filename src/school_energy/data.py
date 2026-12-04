"""Input tables, validation and reproducible demonstration profiles."""

from dataclasses import dataclass
from math import pi
from pathlib import Path

import numpy as np
import pandas as pd


SCHOOL_FIELDS = [
    "school_id", "tariff", "students", "hvac_kw", "lighting_kw", "fan_kw",
    "initial_temp_c", "initial_co2_ppm",
]
PROFILE_FIELDS = [
    "school_id", "hour", "base_kw", "pv_kw", "outdoor_temp_c", "setpoint_c", "occupancy",
    "co2_limit_ppm", "students_present", "hvac_efficiency", "heat_loss_kw_c",
    "heat_capacity_kwh_c", "co2_rate_ppm_h_student", "air_exchange_fraction",
    "dam_eur_kwh", "grid_kgco2_kwh",
]
BUILDING_FIELDS = [
    "school_id", "students", "u_w_m2k", "c_j_m2k", "hvac_efficiency",
    "co2_m3_s_w", "air_exchange_fraction",
]


@dataclass(frozen=True)
class CommunityData:
    schools: pd.DataFrame
    profiles: pd.DataFrame

    @property
    def hours(self) -> int:
        return len(self.profiles) // len(self.schools)


def require_columns(frame: pd.DataFrame, fields: list[str], name: str) -> None:
    if missing := set(fields) - set(frame):
        raise ValueError(f"{name} is missing: {', '.join(sorted(missing))}.")
    if frame.empty:
        raise ValueError(f"{name} must contain at least one row.")


def numeric_fields(frame: pd.DataFrame, fields: list[str], name: str) -> None:
    for field in fields:
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
        if not np.isfinite(frame[field]).all():
            raise ValueError(f"{name}.{field} must contain only finite numbers.")


def validate(schools: pd.DataFrame, profiles: pd.DataFrame) -> CommunityData:
    """Return canonical copies indexed by school and by (school, hour)."""
    schools, profiles = schools.copy(), profiles.copy()
    require_columns(schools, SCHOOL_FIELDS, "schools.csv")
    require_columns(profiles, PROFILE_FIELDS, "profiles.csv")
    numeric_fields(schools, SCHOOL_FIELDS[2:], "schools.csv")
    numeric_fields(profiles, PROFILE_FIELDS[1:], "profiles.csv")

    for frame in (schools, profiles):
        frame["school_id"] = frame["school_id"].astype("string").str.strip()
        if frame["school_id"].isna().any() or frame["school_id"].eq("").any():
            raise ValueError("school_id must be present in both tables.")
    if schools["school_id"].duplicated().any():
        raise ValueError("Each school_id must appear once in schools.csv.")
    schools["tariff"] = schools["tariff"].astype("string").str.strip().str.upper()
    if not schools["tariff"].isin(["G21", "G22"]).all():
        raise ValueError("tariff must be G21 or G22.")

    school_nonnegative = ["students", "hvac_kw", "lighting_kw", "fan_kw", "initial_co2_ppm"]
    profile_nonnegative = [
        "base_kw", "pv_kw", "co2_limit_ppm", "students_present", "heat_loss_kw_c",
        "co2_rate_ppm_h_student", "grid_kgco2_kwh",
    ]
    for frame, fields in ((schools, school_nonnegative), (profiles, profile_nonnegative)):
        if (negative := frame[fields].lt(0).any()).any():
            raise ValueError(f"These fields must be nonnegative: {', '.join(negative.index[negative])}.")
    for field in ("occupancy", "air_exchange_fraction", "hvac_efficiency"):
        if not profiles[field].between(0, 1).all():
            raise ValueError(f"{field} must be in [0, 1].")
    if profiles["heat_capacity_kwh_c"].le(0).any():
        raise ValueError("heat_capacity_kwh_c must be positive.")
    if profiles["hvac_efficiency"].le(0).any():
        raise ValueError("hvac_efficiency must be positive.")
    if profiles["hour"].lt(0).any() or profiles["hour"].mod(1).ne(0).any():
        raise ValueError("hour must be a nonnegative integer.")
    if set(profiles["school_id"]) != set(schools["school_id"]):
        raise ValueError("The two input tables must contain the same school IDs.")
    student_counts = profiles["school_id"].map(schools.set_index("school_id")["students"])
    if profiles["students_present"].gt(student_counts).any():
        raise ValueError("students_present exceeds the school total.")

    profiles = profiles.sort_values(["school_id", "hour"])
    hours = profiles["hour"].nunique()
    expected = list(range(hours))
    for school, group in profiles.groupby("school_id", sort=False):
        if group["hour"].tolist() != expected:
            raise ValueError(f"{school} requires one row per hour, from 0 to {hours - 1}.")
    profiles["hour"] = profiles["hour"].astype(int)
    return CommunityData(schools.set_index("school_id").sort_index(), profiles.set_index(["school_id", "hour"]))


def read_community(folder: Path) -> CommunityData:
    """Read the schools.csv and profiles.csv input contract."""
    return validate(
        pd.read_csv(folder / "schools.csv", dtype={"school_id": "string"}, keep_default_na=False),
        pd.read_csv(folder / "profiles.csv", dtype={"school_id": "string"}, keep_default_na=False),
    )


def write_community(data: CommunityData, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    data.schools.to_csv(folder / "schools.csv")
    data.profiles.to_csv(folder / "profiles.csv")


def read_buildings(path: Path) -> pd.DataFrame:
    """Read optional physical building parameters for the demo generator."""
    frame = pd.read_csv(path, dtype={"school_id": "string"}, keep_default_na=False)
    require_columns(frame, BUILDING_FIELDS, "buildings.csv")
    numeric_fields(frame, BUILDING_FIELDS[1:], "buildings.csv")
    ids = frame["school_id"].str.strip()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError("buildings.csv requires nonempty, unique school IDs.")
    if frame[["students", "c_j_m2k", "hvac_efficiency"]].le(0).any().any():
        raise ValueError("Building students, thermal capacity and HVAC efficiency must be positive.")
    if frame[["u_w_m2k", "co2_m3_s_w"]].lt(0).any().any():
        raise ValueError("Building heat loss and CO₂ generation must be nonnegative.")
    if not (frame["hvac_efficiency"].le(1).all() and frame["air_exchange_fraction"].between(0, 1).all()):
        raise ValueError("Building HVAC efficiency and air exchange must be in [0, 1].")
    return frame.assign(school_id=ids).set_index("school_id")


def generate_demo(
    school_count: int,
    hours: int,
    seed: int,
    g21_count: int,
    buildings: pd.DataFrame | None = None,
    outdoor_co2_ppm: float = 420,
) -> CommunityData:
    """Generate illustrative profiles, optionally using supplied building physics."""
    if school_count < 1 or hours < 1 or not 0 <= g21_count <= school_count:
        raise ValueError("Provide positive schools and hours and a G21 count within the school count.")
    ids = [f"S{i + 1:02d}" for i in range(school_count)]
    building_rows = buildings.to_dict("index") if buildings is not None else {}
    if unknown := building_rows.keys() - set(ids):
        raise ValueError(f"Unknown demo school ID(s) in buildings.csv: {', '.join(sorted(unknown))}.")
    rng = np.random.default_rng(seed)
    time = np.arange(hours)
    clock = time % 24
    dam = np.clip(
        0.08 + 0.06 * np.sin(2 * pi * (clock - 7) / 24) + 0.02 * np.cos(2 * pi * clock / 12)
        + rng.normal(0, 0.008, hours), 0.04, 0.22,
    )
    grid_co2 = np.clip(0.28 + 0.10 * np.sin(2 * pi * (clock - 4) / 24), 0.12, 0.42)

    schools, profiles = [], []
    for school_id in ids:
        archetype = int(rng.choice(3, p=[0.35, 0.40, 0.25]))
        size = (0.6, 1.0, 1.4)[archetype]
        students = int((200, 450, 650)[archetype] * rng.uniform(0.85, 1.15))
        installed_kva = rng.uniform(12, 35) if archetype == 0 else rng.uniform(35, 140) * size
        age = int(rng.choice(3, p=[0.4, 0.35, 0.25]))
        efficiency = (0.78, 0.85, 0.92)[age]
        heat_loss = (0.70, 0.55, 0.38)[age]
        heat_capacity = (3.8, 4.5, 5.5)[age]
        co2_rate = 0.006
        occupied_exchange = 0.9
        hvac_kw, light_kw, fan_kw = 20 * size, 10 * size, 5 * size
        pv_capacity = 25 * size * rng.uniform(0.8, 1.2)
        full_end, partial_end, partial_fraction = ((13, 15, 0.3), (15, 18, 0.5), (16, 20, 0.4))[archetype]

        if building := building_rows.get(school_id):
            students = building["students"]
            size = students / 250
            area = 8 * students
            volume = 3.5 * area
            heat_loss = building["u_w_m2k"] * area / 1_000
            heat_capacity = building["c_j_m2k"] * area / 3_600_000
            co2_rate = building["co2_m3_s_w"] * 100 * 3_600 * 1_000_000 / volume
            efficiency = building["hvac_efficiency"]
            occupied_exchange = building["air_exchange_fraction"]
            hvac_kw = heat_loss * 20 * 1.3 / efficiency
            light_kw, fan_kw = 10 * size, 5 * size
            installed_kva, pv_capacity = 0.05 * area, 0.015 * area
            if students < 100:
                full_end, partial_end, partial_fraction = 12, 14, 0.4
            elif students < 350:
                full_end, partial_end, partial_fraction = 13, 15, 0.3
            elif students < 600:
                full_end, partial_end, partial_fraction = 15, 18, 0.5
            else:
                full_end, partial_end, partial_fraction = 16, 20, 0.4

        full = (8 <= clock) & (clock <= full_end)
        partial = (full_end < clock) & (clock <= partial_end)
        occupancy = np.select([full, partial], [1.0, partial_fraction])
        setpoint = np.select([full, partial], [21.0, 20.0], default=18.0)
        base = np.maximum(1.5 + 14 * occupancy * size + 2.5 * np.sin(2 * pi * (clock - 9) / 24)
                          + rng.normal(0, 1, hours), size)
        sun = np.where((7 < clock) & (clock < 18), np.sin(pi * (clock - 7) / 11), 0.0)
        schools.append({
            "school_id": school_id, "tariff": "G22", "students": students, "hvac_kw": hvac_kw,
            "lighting_kw": light_kw, "fan_kw": fan_kw, "initial_temp_c": setpoint[0],
            "initial_co2_ppm": outdoor_co2_ppm, "installed_kva": installed_kva,
            "data_source": "supplied_building_parameters" if building else "synthetic",
        })
        profiles.append(pd.DataFrame({
            "school_id": school_id, "hour": time, "base_kw": base,
            "pv_kw": pv_capacity * sun * rng.uniform(0.8, 1.0, hours),
            "outdoor_temp_c": 15 + 8 * np.sin(2 * pi * (clock - 6) / 24) + rng.normal(0, 1.2, hours),
            "setpoint_c": setpoint, "occupancy": occupancy,
            "co2_limit_ppm": np.select([full, partial], [1000, 1200], default=1500),
            "students_present": np.select([full, partial], [students, int(students * 0.2)]),
            "hvac_efficiency": efficiency, "heat_loss_kw_c": heat_loss,
            "heat_capacity_kwh_c": heat_capacity, "co2_rate_ppm_h_student": co2_rate,
            "air_exchange_fraction": np.select([full, partial], [occupied_exchange, min(0.6, occupied_exchange)], default=0.2),
            "dam_eur_kwh": dam, "grid_kgco2_kwh": grid_co2,
        }))

    metadata = pd.DataFrame(schools)
    g21_indices = metadata.sort_values(["installed_kva", "school_id"]).index[:g21_count]
    metadata.loc[g21_indices, "tariff"] = "G21"
    return validate(metadata, pd.concat(profiles, ignore_index=True))
