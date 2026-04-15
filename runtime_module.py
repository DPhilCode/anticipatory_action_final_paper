from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Iterable

import numpy as np
import pandas as pd

from data_module import sample_population_grid
from optimization_module import AidTypeConfig, ModelConfig, clone_aid_types, run_optimization


def benchmark_runtime(
    df: pd.DataFrame,
    aid_types: dict[str, AidTypeConfig],
    config: ModelConfig,
    sample_sizes: Iterable[int] = (500, 1_000, 2_000, 4_000),
    repeats: int = 1,
    random_seed: int = 42,
    scale_budgets_to_sample: bool = True,
) -> pd.DataFrame:
    """
    Benchmark solve time by sampling progressively larger subsets of the real grid.

    By default, budgets are scaled by the sample share so the benchmark remains
    representative when it is run on a fraction of the district rather than the
    full Purba Medinipur grid.
    """
    rows: list[dict[str, object]] = []
    full_size = max(len(df), 1)

    for sample_size in sample_sizes:
        for repeat in range(1, int(repeats) + 1):
            sampled = sample_population_grid(
                df=df,
                sample_size=min(int(sample_size), len(df)),
                random_seed=random_seed + repeat + int(sample_size),
            )
            benchmark_config = deepcopy(config)
            if scale_budgets_to_sample:
                sample_share = len(sampled) / float(full_size)
                benchmark_config = replace(
                    benchmark_config,
                    budgets=[float(budget) * sample_share for budget in benchmark_config.budgets],
                )

            try:
                result = run_optimization(
                    df=sampled,
                    aid_types=clone_aid_types(aid_types),
                    config=benchmark_config,
                )
                summary = result["summary"]
                status = summary["status"]
                build_time = float(summary["build_time_seconds"])
                solve_time = float(summary["solve_time_seconds"])
                runtime = float(summary["total_runtime_seconds"])
            except Exception as exc:
                status = f"error: {exc}"
                build_time = np.nan
                solve_time = np.nan
                runtime = np.nan

            rows.append(
                {
                    "SampleSize": int(sample_size),
                    "Repeat": int(repeat),
                    "Cells": int(len(sampled)),
                    "AidTypes": int(len(clone_aid_types(aid_types))),
                    "TimePeriods": int(len(benchmark_config.budgets)),
                    "Status": status,
                    "BuildTimeSeconds": build_time,
                    "SolveTimeSeconds": solve_time,
                    "RuntimeSeconds": runtime,
                }
            )

    return pd.DataFrame(rows)


def simulate_pixels(
    num_pixels: int,
    num_groups: int = 10,
    random_seed: int = 42,
    vulnerability_range: tuple[float, float] = (0.0, 1.0),
) -> pd.DataFrame:
    """
    Generate a synthetic dataframe for scalability experiments.
    """
    rng = np.random.default_rng(random_seed)
    cell_ids = np.arange(int(num_pixels), dtype=int)

    df = pd.DataFrame(
        {
            "Cell_ID": cell_ids,
            "Population": rng.integers(10, 1_000, size=int(num_pixels)).astype(float),
            "Vulnerability": rng.uniform(
                float(vulnerability_range[0]),
                float(vulnerability_range[1]),
                size=int(num_pixels),
            ),
            "Group": rng.integers(0, max(int(num_groups), 1), size=int(num_pixels)),
            "x": rng.uniform(80.0, 90.0, size=int(num_pixels)),
            "y": rng.uniform(20.0, 30.0, size=int(num_pixels)),
        }
    )
    df["Group"] = df["Group"].map(lambda value: f"G{int(value) + 1:02d}")
    df["NeedScore"] = df["Population"] * df["Vulnerability"]
    return df


def benchmark_synthetic_runtime(
    base_config: ModelConfig,
    aid_types: dict[str, AidTypeConfig],
    pixel_sizes: Iterable[int],
    solver_list: Iterable[str],
    model_variants: Iterable[dict[str, object]],
    repeats: int = 1,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Benchmark runtime across synthetic instance sizes and policy configurations.
    """
    rows: list[dict[str, object]] = []

    for variant in model_variants:
        title = str(variant.get("title", "Configuration"))
        overrides = dict(variant.get("config_overrides", {}))

        for solver_name in solver_list:
            for pixel_size in pixel_sizes:
                for repeat in range(1, int(repeats) + 1):
                    df_synthetic = simulate_pixels(
                        num_pixels=int(pixel_size),
                        num_groups=int(variant.get("num_groups", 10)),
                        random_seed=random_seed + repeat + int(pixel_size),
                    )
                    config = replace(
                        base_config,
                        solver_name=str(solver_name),
                        **overrides,
                    )
                    result = run_optimization(
                        df=df_synthetic,
                        aid_types=clone_aid_types(aid_types),
                        config=deepcopy(config),
                    )
                    summary = result["summary"]
                    rows.append(
                        {
                            "Configuration": title,
                            "Solver": str(solver_name),
                            "Cells": int(summary["n_cells"]),
                            "Repeat": int(repeat),
                            "Status": summary["status"],
                            "BuildTimeSeconds": float(summary["build_time_seconds"]),
                            "SolveTimeSeconds": float(summary["solve_time_seconds"]),
                            "RuntimeSeconds": float(summary["total_runtime_seconds"]),
                        }
                    )

    return pd.DataFrame(rows)
