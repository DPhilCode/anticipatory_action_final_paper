from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from data_module import DISTRICT_NAME, assign_groups, load_population_grid


SUPPORTED_SHAPES = ("circular", "elliptical", "vertical_line", "wavy_line")


@dataclass(frozen=True)
class HazardConfig:
    """
    One synthetic hazard component.

    `spread` is defined on normalized coordinates in [0, 1], which keeps the
    sliders intuitive even though the underlying map uses the real district CRS.
    """

    shape: str
    n_centers: int = 2
    spread: float = 0.12
    ellipse_ratio: float = 2.0


def _normalise(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    span = float(values.max() - values.min())
    if span <= 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - values.min()) / span


def _prepare_configs(hazard_configs: Iterable[HazardConfig | dict] | None) -> list[HazardConfig]:
    if hazard_configs is None:
        return [HazardConfig(shape="circular", n_centers=2, spread=0.12)]

    prepared: list[HazardConfig] = []
    for cfg in hazard_configs:
        prepared.append(cfg if isinstance(cfg, HazardConfig) else HazardConfig(**cfg))
    if not prepared:
        raise ValueError("At least one hazard shape is required.")
    return prepared


def _shape_surface(
    x: np.ndarray,
    y: np.ndarray,
    cfg: HazardConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    shape = cfg.shape.strip().lower()
    if shape not in SUPPORTED_SHAPES:
        raise ValueError(f"Unsupported shape '{cfg.shape}'. Supported values: {SUPPORTED_SHAPES}")

    spread = max(float(cfg.spread), 1e-6)
    ellipse_ratio = max(float(cfg.ellipse_ratio), 1.0)
    pieces: list[np.ndarray] = []

    for _ in range(max(int(cfg.n_centers), 1)):
        cx = float(rng.uniform(0.10, 0.90))
        cy = float(rng.uniform(0.10, 0.90))

        if shape == "circular":
            distance = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        elif shape == "elliptical":
            distance = np.sqrt((x - cx) ** 2 + ((y - cy) * ellipse_ratio) ** 2)
        elif shape == "vertical_line":
            distance = np.abs(x - cx)
        else:
            amplitude = float(rng.uniform(0.06, 0.18))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            frequency = float(rng.uniform(1.5, 3.0))
            wave_x = cx + amplitude * np.sin((2.0 * np.pi * frequency * (y - cy)) + phase)
            distance = np.abs(x - wave_x)

        pieces.append(np.exp(-0.5 * (distance / spread) ** 2))

    return np.max(np.vstack(pieces), axis=0)


def simulate_vulnerability(
    base_dir: str,
    hazard_configs: Iterable[HazardConfig | dict] | None = None,
    combine_method: str = "max",
    master_seed: int = 42,
    district_name: str = DISTRICT_NAME,
    group_method: str = "x_bands",
    num_groups: int = 4,
    drop_zero_population: bool = True,
    base_grid_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Clip the Purba Medinipur raster and generate a synthetic vulnerability field.

    Vulnerability is stored on [0, 1]. The app renders it as a percentage.
    """
    combine_method = str(combine_method).strip().lower()
    if combine_method not in {"max", "sum"}:
        raise ValueError("combine_method must be either 'max' or 'sum'.")

    if base_grid_df is None:
        df = load_population_grid(base_dir=base_dir, district_name=district_name).copy()
    else:
        df = base_grid_df.copy().reset_index(drop=True)
    if drop_zero_population:
        df = df.loc[df["Population"] > 0].copy().reset_index(drop=True)
        df["Cell_ID"] = np.arange(len(df), dtype=int)

    prepared_configs = _prepare_configs(hazard_configs)
    rng = np.random.default_rng(master_seed)

    x_norm = _normalise(df["x"].to_numpy(dtype=float))
    y_norm = _normalise(df["y"].to_numpy(dtype=float))
    surfaces = [_shape_surface(x_norm, y_norm, cfg, rng) for cfg in prepared_configs]

    stacked = np.vstack(surfaces)
    vulnerability = stacked.max(axis=0) if combine_method == "max" else np.clip(stacked.sum(axis=0), 0.0, 1.0)

    out = df.copy()
    out["Vulnerability"] = np.clip(vulnerability, 0.0, 1.0)
    out["NeedScore"] = out["Population"] * out["Vulnerability"]
    out = assign_groups(out, method=group_method, num_groups=num_groups)
    out["District"] = district_name
    return out


def simulate_scenarios(
    df_base: pd.DataFrame,
    n_scenarios: int = 10,
    perturb_magnitude: float = 0.08,
    random_seed: int = 999,
) -> list[dict[str, object]]:
    """
    Create deterministic stress-test scenarios around the base vulnerability map.

    Each scenario perturbs vulnerability on [0, 1] and keeps all geography fixed.
    """
    if "Vulnerability" not in df_base.columns:
        raise ValueError("df_base must contain a Vulnerability column.")

    rng = np.random.default_rng(random_seed)
    base_vulnerability = df_base["Vulnerability"].to_numpy(dtype=float)
    scenarios: list[dict[str, object]] = []

    for scenario_id in range(1, int(n_scenarios) + 1):
        multiplicative_noise = rng.normal(1.0, perturb_magnitude / 2.0, size=len(df_base))
        additive_noise = rng.normal(0.0, perturb_magnitude / 4.0, size=len(df_base))
        perturbed = np.clip(base_vulnerability * multiplicative_noise + additive_noise, 0.0, 1.0)

        df_scenario = df_base.copy()
        df_scenario["Vulnerability"] = perturbed
        df_scenario["NeedScore"] = df_scenario["Population"] * df_scenario["Vulnerability"]
        scenarios.append({"scenario_id": f"S{scenario_id:02d}", "df": df_scenario})

    return scenarios


def hazard_configs_to_frame(hazard_configs: Iterable[HazardConfig | dict]) -> pd.DataFrame:
    """
    Convert hazard component settings into a dataframe.
    """

    rows = []
    for cfg in _prepare_configs(hazard_configs):
        rows.append(asdict(cfg))
    return pd.DataFrame(rows)


def hazard_configs_from_frame(df_hazards: pd.DataFrame) -> list[HazardConfig]:
    """
    Reconstruct hazard component settings from a dataframe.
    """

    required = {"shape", "n_centers", "spread", "ellipse_ratio"}
    missing = required.difference(df_hazards.columns)
    if missing:
        raise ValueError(f"Hazard table is missing columns: {sorted(missing)}")

    configs: list[HazardConfig] = []
    for row in df_hazards.to_dict(orient="records"):
        configs.append(
            HazardConfig(
                shape=str(row["shape"]).strip().lower(),
                n_centers=int(row["n_centers"]),
                spread=float(row["spread"]),
                ellipse_ratio=float(row["ellipse_ratio"]),
            )
        )
    return configs
