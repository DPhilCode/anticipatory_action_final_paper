from __future__ import annotations

from dataclasses import replace
from math import ceil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comparison_module import run_blanket_allocation
from data_module import DISTRICT_NAME, load_population_context, load_population_grid
from optimization_module import AidTypeConfig, ModelConfig, clone_aid_types, run_optimization
from runtime_module import benchmark_synthetic_runtime
from simulation_module import HazardConfig, simulate_vulnerability


def apply_publication_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 300,
            "figure.figsize": (12, 6),
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def generate_random_hazard_scenarios(
    num_scenarios: int,
    scenario_seed: int = 42,
) -> list[dict[str, object]]:
    """
    Build random hazard scenarios for the comparison notebook.
    """
    rng = np.random.default_rng(scenario_seed)
    possible_shapes = ["circular", "elliptical", "vertical_line", "wavy_line"]
    scenarios: list[dict[str, object]] = []

    for scenario_id in range(1, int(num_scenarios) + 1):
        num_hazards = int(rng.integers(1, 4))
        hazard_configs: list[HazardConfig] = []
        for _ in range(num_hazards):
            shape = str(rng.choice(possible_shapes))
            ellipse_ratio = float(rng.uniform(1.5, 3.5)) if shape == "elliptical" else 2.0
            hazard_configs.append(
                HazardConfig(
                    shape=shape,
                    n_centers=int(rng.integers(1, 4)),
                    spread=float(rng.uniform(0.03, 0.14)),
                    ellipse_ratio=ellipse_ratio,
                )
            )

        scenarios.append(
            {
                "scenario_id": scenario_id,
                "hazard_configs": hazard_configs,
                "combine_method": str(rng.choice(["max", "sum"])),
            }
        )

    return scenarios


def load_publication_context(
    base_dir: str | Path,
    district_name: str = DISTRICT_NAME,
) -> dict[str, object]:
    reference_da, district_gdf, reference_df = load_population_context(
        base_dir=base_dir,
        district_name=district_name,
    )
    return {
        "reference_da": reference_da,
        "district_gdf": district_gdf,
        "reference_df": reference_df,
    }


def dataframe_to_dataarray(
    reference_da,
    reference_df: pd.DataFrame,
    df_result: pd.DataFrame,
    *,
    time_step: int | None = None,
    value_col: str = "UnitsAllocated",
) :
    """
    Project a dataframe back onto the clipped raster grid for publication plots.
    """
    if time_step is not None and "Time_Step" in df_result.columns:
        plot_df = df_result.loc[df_result["Time_Step"] == int(time_step)].copy()
    else:
        plot_df = df_result.copy()

    if plot_df.empty:
        aggregated = reference_df[["x", "y"]].copy()
        aggregated["Value"] = 0.0
    else:
        merge_cols = ["Cell_ID", "x", "y"]
        if not {"x", "y"}.issubset(plot_df.columns):
            plot_df = plot_df.merge(reference_df[merge_cols], on="Cell_ID", how="left")
        aggregated = (
            plot_df.groupby(["x", "y"], as_index=False)[value_col]
            .sum()
            .rename(columns={value_col: "Value"})
        )

    ordered = reference_df[["x", "y"]].copy()
    ordered = ordered.merge(aggregated, on=["x", "y"], how="left").fillna({"Value": 0.0})

    out_da = reference_da.copy(deep=True)
    arr = np.full(out_da.shape, np.nan, dtype=float)
    valid_mask = ~np.isnan(out_da.values)
    arr[valid_mask] = ordered["Value"].to_numpy(dtype=float)
    out_da.values = arr
    out_da.name = value_col
    return out_da


def run_publication_comparison_experiment(
    base_dir: str | Path,
    aid_types: dict[str, AidTypeConfig],
    config: ModelConfig,
    *,
    num_scenarios: int = 10,
    scenario_seed: int = 1234,
    group_method: str = "x_bands",
    num_groups: int = 10,
    drop_zero_population: bool = False,
) -> dict[str, object]:
    """
    Reproduce the comparison experiment from the paper with the updated model.
    """
    context = load_publication_context(base_dir=base_dir)
    base_grid = load_population_grid(base_dir=base_dir).copy()
    if drop_zero_population:
        base_grid = base_grid.loc[base_grid["Population"] > 0].copy().reset_index(drop=True)
        base_grid["Cell_ID"] = np.arange(len(base_grid), dtype=int)

    scenario_specs = generate_random_hazard_scenarios(
        num_scenarios=num_scenarios,
        scenario_seed=scenario_seed,
    )

    summary_rows: list[dict[str, object]] = []
    details: list[dict[str, object]] = []

    for spec in scenario_specs:
        scenario_id = int(spec["scenario_id"])
        scenario_df = simulate_vulnerability(
            base_dir=str(base_dir),
            hazard_configs=spec["hazard_configs"],
            combine_method=str(spec["combine_method"]),
            master_seed=scenario_seed + (100 * scenario_id),
            group_method=group_method,
            num_groups=num_groups,
            drop_zero_population=drop_zero_population,
            base_grid_df=base_grid,
        )

        optimized_result = run_optimization(
            df=scenario_df,
            aid_types=clone_aid_types(aid_types),
            config=replace(config),
        )
        blanket_result = run_blanket_allocation(
            df=scenario_df,
            aid_types=clone_aid_types(aid_types),
            config=replace(config),
        )

        opt_summary = optimized_result["summary"]
        blanket_summary = blanket_result["summary"]
        summary_rows.append(
            {
                "Scenario": scenario_id,
                "CombineMethod": spec["combine_method"],
                "HV_Coverage_Blanket": blanket_summary["high_vulnerability_coverage_rate"],
                "HV_Coverage_Optimized": opt_summary["high_vulnerability_coverage_rate"],
                "Targeting_Blanket": blanket_summary["targeting_correlation"],
                "Targeting_Optimized": opt_summary["targeting_correlation"],
                "HV_SpendShare_Blanket": blanket_summary["high_vulnerability_spend_share"],
                "HV_SpendShare_Optimized": opt_summary["high_vulnerability_spend_share"],
                "Status_Optimized": opt_summary["status"],
            }
        )
        details.append(
            {
                "scenario_id": scenario_id,
                "combine_method": spec["combine_method"],
                "hazard_configs": spec["hazard_configs"],
                "scenario_df": scenario_df,
                "optimized_result": optimized_result,
                "blanket_result": blanket_result,
            }
        )

    return {
        "summary_df": pd.DataFrame(summary_rows),
        "details": details,
        **context,
    }


def plot_scenario_maps(
    experiment: dict[str, object],
    scenario_id: int,
) -> plt.Figure:
    """
    Plot vulnerability, blanket allocations, and optimized allocations by phase.
    """
    detail = next(item for item in experiment["details"] if int(item["scenario_id"]) == int(scenario_id))
    scenario_df = detail["scenario_df"]
    optimized_result = detail["optimized_result"]
    blanket_result = detail["blanket_result"]
    reference_da = experiment["reference_da"]
    reference_df = experiment["reference_df"]
    district_gdf = experiment["district_gdf"]
    time_steps = sorted(optimized_result["time_summary"]["Time_Step"].astype(int).tolist())

    fig_rows, fig_cols = 3, max(len(time_steps), 1)
    fig, axes = plt.subplots(nrows=fig_rows, ncols=fig_cols, figsize=(5 * fig_cols, 4 * fig_rows), dpi=300)
    if fig_cols == 1:
        axes = np.array(axes).reshape(fig_rows, 1)
    fig.suptitle(
        f"Scenario {scenario_id} (combine={detail['combine_method']})",
        fontsize=12,
    )

    vuln_df = scenario_df[["Cell_ID", "x", "y", "Vulnerability"]].copy()
    vuln_df["Time_Step"] = 1
    vuln_df["UnitsAllocated"] = 100.0 * vuln_df["Vulnerability"]
    vuln_da = dataframe_to_dataarray(
        reference_da,
        reference_df,
        vuln_df,
        time_step=1,
        value_col="UnitsAllocated",
    )
    vuln_da.plot(
        ax=axes[0, 0],
        cmap="Reds",
        add_colorbar=True,
        cbar_kwargs={"label": "Vulnerability"},
    )
    district_gdf.boundary.plot(ax=axes[0, 0], edgecolor="black", linewidth=0.7)
    axes[0, 0].set_title("Vulnerability", fontsize=11)

    for col in range(1, fig_cols):
        axes[0, col].axis("off")

    for time_step in time_steps:
        ax_blanket = axes[1, time_step - 1]
        da_blanket = dataframe_to_dataarray(
            reference_da,
            reference_df,
            blanket_result["allocations"],
            time_step=time_step,
            value_col="UnitsAllocated",
        )
        da_blanket.plot(
            ax=ax_blanket,
            cmap="YlOrRd",
            add_colorbar=True,
            cbar_kwargs={"label": f"Blanket alloc (t={time_step})"},
        )
        district_gdf.boundary.plot(ax=ax_blanket, edgecolor="black", linewidth=0.7)
        ax_blanket.set_title(f"Blanket t={time_step}", fontsize=11)

        ax_optim = axes[2, time_step - 1]
        da_optim = dataframe_to_dataarray(
            reference_da,
            reference_df,
            optimized_result["allocations"],
            time_step=time_step,
            value_col="UnitsAllocated",
        )
        da_optim.plot(
            ax=ax_optim,
            cmap="YlGnBu",
            add_colorbar=True,
            cbar_kwargs={"label": f"Optim alloc (t={time_step})"},
        )
        district_gdf.boundary.plot(ax=ax_optim, edgecolor="black", linewidth=0.7)
        ax_optim.set_title(f"Optimized t={time_step}", fontsize=11)

    plt.tight_layout()
    return fig


def plot_comparison_summary(
    summary_df: pd.DataFrame,
    *,
    high_vulnerability_threshold: float,
) -> plt.Figure:
    """
    Reproduce the three-panel comparison chart from the legacy notebook.
    """
    apply_publication_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, dpi=300, figsize=(12, 4))
    xvals = np.arange(len(summary_df))
    width = 0.35
    color_blanket = plt.cm.YlGn(0.6)
    color_optimized = plt.cm.Blues(0.6)

    ax1.bar(
        xvals - width / 2,
        100.0 * summary_df["HV_Coverage_Blanket"],
        width=width,
        label="Blanket",
        color=color_blanket,
        edgecolor="white",
    )
    ax1.bar(
        xvals + width / 2,
        100.0 * summary_df["HV_Coverage_Optimized"],
        width=width,
        label="Optimized",
        color=color_optimized,
        edgecolor="white",
    )
    ax1.set_xticks(xvals)
    ax1.set_xticklabels([f"Scen {value}" for value in summary_df["Scenario"]], rotation=45, ha="right")
    ax1.set_title(f"Coverage in HV Areas (V>={int(100 * high_vulnerability_threshold)}%)")
    ax1.set_ylabel("Percent (%)")
    ax1.legend(frameon=True)

    ax2.bar(
        xvals - width / 2,
        summary_df["Targeting_Blanket"],
        width=width,
        label="Blanket",
        color=color_blanket,
        edgecolor="white",
    )
    ax2.bar(
        xvals + width / 2,
        summary_df["Targeting_Optimized"],
        width=width,
        label="Optimized",
        color=color_optimized,
        edgecolor="white",
    )
    ax2.axhline(0, color="k", linewidth=0.8)
    ax2.set_xticks(xvals)
    ax2.set_xticklabels([f"Scen {value}" for value in summary_df["Scenario"]], rotation=45, ha="right")
    ax2.set_title("Corr(Spend, Vulnerability)")

    ax3.bar(
        xvals - width / 2,
        100.0 * summary_df["HV_SpendShare_Blanket"],
        width=width,
        label="Blanket",
        color=color_blanket,
        edgecolor="white",
    )
    ax3.bar(
        xvals + width / 2,
        100.0 * summary_df["HV_SpendShare_Optimized"],
        width=width,
        label="Optimized",
        color=color_optimized,
        edgecolor="white",
    )
    ax3.set_xticks(xvals)
    ax3.set_xticklabels([f"Scen {value}" for value in summary_df["Scenario"]], rotation=45, ha="right")
    ax3.set_ylabel("Percent (%)")
    ax3.set_title(f"Spend Share to HV Areas (V>={int(100 * high_vulnerability_threshold)}%)")

    plt.tight_layout()
    return fig


def default_runtime_variants() -> list[dict[str, object]]:
    return [
        {
            "title": "Config A: No Equity, No HV",
            "config_overrides": {
                "equity_mode": "none",
                "equity_tolerance": 0.0,
                "high_vulnerability_budget_share": 0.0,
            },
        },
        {
            "title": "Config B: Per-capita equity",
            "config_overrides": {
                "equity_mode": "per_capita_spend",
                "equity_tolerance": 5.0,
                "high_vulnerability_budget_share": 0.0,
            },
        },
        {
            "title": "Config C: Equity + HV floor",
            "config_overrides": {
                "equity_mode": "per_capita_spend",
                "equity_tolerance": 1.0,
                "high_vulnerability_budget_share": 0.2,
            },
        },
    ]


def run_publication_runtime_experiment(
    aid_types: dict[str, AidTypeConfig],
    base_config: ModelConfig,
    *,
    pixel_sizes: tuple[int, ...] = (1_000, 5_000, 10_000, 15_000, 20_000, 25_000, 30_000),
    solvers: tuple[str, ...] = ("cbc", "appsi_highs"),
    repeats: int = 1,
    random_seed: int = 42,
) -> pd.DataFrame:
    return benchmark_synthetic_runtime(
        base_config=base_config,
        aid_types=aid_types,
        pixel_sizes=pixel_sizes,
        solver_list=solvers,
        model_variants=default_runtime_variants(),
        repeats=repeats,
        random_seed=random_seed,
    )


def plot_runtime_facets(runtime_df: pd.DataFrame) -> plt.Figure:
    """
    Reproduce the faceted runtime plot style from the legacy script.
    """
    apply_publication_style()
    configurations = runtime_df["Configuration"].dropna().unique().tolist()
    n_panels = len(configurations)
    n_cols = 3
    n_rows = ceil(max(n_panels, 1) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows), sharey=True)
    axes = np.array(axes).reshape(n_rows, n_cols)
    axes_flat = axes.ravel()
    color_map = {
        "cbc": plt.cm.Greens(0.6),
        "appsi_highs": plt.cm.Blues(0.6),
        "glpk": plt.cm.Purples(0.6),
    }

    for idx, configuration in enumerate(configurations):
        ax = axes_flat[idx]
        ax.set_title(configuration, fontsize=12)
        subset = runtime_df.loc[runtime_df["Configuration"] == configuration].copy()

        for solver_name in subset["Solver"].dropna().unique():
            solver_subset = (
                subset.loc[subset["Solver"] == solver_name]
                .groupby("Cells", as_index=False)["RuntimeSeconds"]
                .mean()
                .sort_values("Cells")
            )
            ax.plot(
                solver_subset["Cells"],
                solver_subset["RuntimeSeconds"],
                marker="o",
                color=color_map.get(solver_name, plt.cm.Greys(0.6)),
                linewidth=2,
                label=solver_name,
            )

        ax.set_xlabel("Number of Pixels", fontsize=10)
        if idx % n_cols == 0:
            ax.set_ylabel("Computation Time (s)", fontsize=10)
        ax.grid(False)

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    if n_panels > 0:
        handles, labels = axes_flat[min(n_panels - 1, len(axes_flat) - 1)].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=max(len(labels), 1),
            frameon=True,
            prop={"size": 12},
        )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.10)
    return fig
