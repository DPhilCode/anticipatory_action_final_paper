from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

try:
    import pyomo.environ as pyo
except Exception:  # pragma: no cover
    pyo = None


@dataclass
class AidTypeConfig:
    """
    One aid type in the allocation model.

    `benefit_weight` is the objective-side effectiveness multiplier.
    `coverage_per_unit` is the coverage-side conversion used for reporting and
    the no-oversupply cap. Keeping them separate avoids giving one parameter two
    different meanings.
    """

    cost: float
    benefit_weight: float
    coverage_per_unit: float
    min_alloc: float = 0.0
    max_alloc: float = 0.0
    capacity: float | None = None
    enabled: bool = True
    is_integer: bool = False
    early_only: bool = False


@dataclass
class ModelConfig:
    """
    Solver and policy settings for one optimization run.
    """

    budgets: list[float]
    solver_name: str = "appsi_highs"
    budget_mode: str = "at_most"  # {"at_most", "exact"}
    equity_mode: str = "per_capita_spend"  # {"none", "absolute_spend", "per_capita_spend", "per_need_spend"}
    equity_tolerance: float = 5.0
    high_vulnerability_threshold: float = 0.70
    high_vulnerability_budget_share: float = 0.0  # gamma
    early_bonus: float = 0.0
    time_weights: list[float] | None = None
    group_column: str = "Group"
    coverage_cap_ratio: float = 1.0
    solver_time_limit_seconds: int | None = None
    stream_solver: bool = False


def default_aid_types(
    enable_seedlings: bool = True,
    enable_protective: bool = True,
) -> dict[str, AidTypeConfig]:
    """
    Return the default aid-type assumptions used by the app and notebooks.
    """

    return {
        "cash": AidTypeConfig(
            cost=1.0,
            benefit_weight=1.00,
            coverage_per_unit=1.00,
            min_alloc=0.0,
            max_alloc=2_000.0,
            capacity=None,
            enabled=True,
            is_integer=False,
            early_only=False,
        ),
        "seedlings": AidTypeConfig(
            cost=0.5,
            benefit_weight=0.90,
            coverage_per_unit=0.60,
            min_alloc=0.0,
            max_alloc=500.0,
            capacity=5_000.0,
            enabled=enable_seedlings,
            is_integer=True,
            early_only=False,
        ),
        "protective": AidTypeConfig(
            cost=2.0,
            benefit_weight=0.80,
            coverage_per_unit=0.50,
            min_alloc=0.0,
            max_alloc=300.0,
            capacity=2_000.0,
            enabled=enable_protective,
            is_integer=True,
            early_only=False,
        ),
    }


def clone_aid_types(aid_types: dict[str, AidTypeConfig]) -> dict[str, AidTypeConfig]:
    """
    Deep-copy aid-type settings before scenario-specific edits.
    """

    return {name: deepcopy(cfg) for name, cfg in aid_types.items()}


def enabled_aid_types(aid_types: dict[str, AidTypeConfig]) -> dict[str, AidTypeConfig]:
    """
    Keep only active aid types and require at least one available item.
    """

    enabled = {name: cfg for name, cfg in aid_types.items() if bool(cfg.enabled)}
    if not enabled:
        raise ValueError("At least one aid type must be enabled.")
    return enabled


def _time_weights(config: ModelConfig) -> list[float]:
    horizon = len(config.budgets)
    if config.time_weights is not None:
        if len(config.time_weights) != horizon:
            raise ValueError("time_weights must have the same length as budgets.")
        return [float(value) for value in config.time_weights]

    if horizon <= 1:
        return [1.0]

    return [
        1.0 + (float(config.early_bonus) * (horizon - 1 - idx) / (horizon - 1))
        for idx in range(horizon)
    ]


def _build_solver(solver_name: str, time_limit: int | None, stream_solver: bool):
    if pyo is None:
        raise ImportError(
            "Pyomo is not installed. Install pyomo and a MILP solver such as HiGHS, CBC, or GLPK."
        )

    candidates = [solver_name]
    if solver_name == "appsi_highs":
        candidates.append("highs")
    elif solver_name == "highs":
        candidates.append("appsi_highs")

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            solver = pyo.SolverFactory(candidate)
            if solver is None:
                continue
            if hasattr(solver, "available"):
                try:
                    available = solver.available(exception_flag=False)
                except TypeError:
                    available = solver.available()
                if not bool(available):
                    continue
            if hasattr(solver, "config"):
                if hasattr(solver.config, "stream_solver"):
                    solver.config.stream_solver = bool(stream_solver)
                if time_limit is not None and hasattr(solver.config, "time_limit"):
                    solver.config.time_limit = float(time_limit)
            return solver, candidate
        except Exception as exc:  # pragma: no cover
            last_error = exc

    message = f"No available solver found for requested solver '{solver_name}'."
    if last_error is not None:
        message += f" Last error: {last_error}"
    raise RuntimeError(message)


def _extract_solver_status(results: Any) -> tuple[str, str]:
    if results is None:
        return "unknown", "unknown"
    if hasattr(results, "solver"):
        status = getattr(results.solver, "status", "unknown")
        termination = getattr(results.solver, "termination_condition", "unknown")
        return str(status), str(termination)
    termination = getattr(results, "termination_condition", "unknown")
    return str(termination), str(termination)


def _prepare_input_df(df: pd.DataFrame, group_column: str) -> pd.DataFrame:
    required = {"Cell_ID", "x", "y", "Population", "Vulnerability"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Input dataframe is missing required columns: {sorted(missing)}")

    out = df.copy().reset_index(drop=True)
    out["Population"] = pd.to_numeric(out["Population"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["Vulnerability"] = pd.to_numeric(out["Vulnerability"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)

    if group_column not in out.columns:
        out[group_column] = "G01"
    out[group_column] = out[group_column].astype(str)
    out["NeedScore"] = out["Population"] * out["Vulnerability"]
    return out


def _group_metric_value(
    spend: float,
    population: float,
    need_score: float,
    equity_mode: str,
) -> float:
    if equity_mode == "absolute_spend":
        return float(spend)
    if equity_mode == "per_capita_spend":
        return float(spend) / max(float(population), 1e-9)
    if equity_mode == "per_need_spend":
        return float(spend) / max(float(need_score), 1e-9)
    return np.nan


def _safe_pearson_corr(left: pd.Series, right: pd.Series) -> float:
    if len(left) < 2 or len(right) < 2:
        return 0.0
    if float(left.std(ddof=0)) <= 1e-12 or float(right.std(ddof=0)) <= 1e-12:
        return 0.0
    corr = left.corr(right, method="pearson")
    return 0.0 if pd.isna(corr) else float(corr)


def aid_types_to_frame(aid_types: dict[str, AidTypeConfig]) -> pd.DataFrame:
    """
    Convert aid-type settings into a tabular representation.
    """

    rows: list[dict[str, Any]] = []
    for aid_name, cfg in aid_types.items():
        rows.append(
            {
                "AidType": aid_name,
                "Enabled": cfg.enabled,
                "IsInteger": cfg.is_integer,
                "Cost": cfg.cost,
                "BenefitWeight": cfg.benefit_weight,
                "CoveragePerUnit": cfg.coverage_per_unit,
                "MinPerCellPerPhase": cfg.min_alloc,
                "MaxPerCellPerPhase": cfg.max_alloc,
                "Capacity": np.nan if cfg.capacity is None else cfg.capacity,
                "EarlyOnly": cfg.early_only,
            }
        )
    return pd.DataFrame(rows)


def aid_types_from_frame(df_aid: pd.DataFrame) -> dict[str, AidTypeConfig]:
    """
    Reconstruct aid-type settings from a tabular representation.
    """

    required = {
        "AidType",
        "Enabled",
        "IsInteger",
        "Cost",
        "BenefitWeight",
        "CoveragePerUnit",
        "MinPerCellPerPhase",
        "MaxPerCellPerPhase",
        "Capacity",
        "EarlyOnly",
    }
    missing = required.difference(df_aid.columns)
    if missing:
        raise ValueError(f"Aid parameter table is missing columns: {sorted(missing)}")

    aid_types: dict[str, AidTypeConfig] = {}
    for row in df_aid.to_dict(orient="records"):
        raw_capacity = row["Capacity"]
        capacity = None if pd.isna(raw_capacity) else float(raw_capacity)
        aid_types[str(row["AidType"])] = AidTypeConfig(
            cost=float(row["Cost"]),
            benefit_weight=float(row["BenefitWeight"]),
            coverage_per_unit=float(row["CoveragePerUnit"]),
            min_alloc=float(row["MinPerCellPerPhase"]),
            max_alloc=float(row["MaxPerCellPerPhase"]),
            capacity=capacity,
            enabled=bool(row["Enabled"]),
            is_integer=bool(row["IsInteger"]),
            early_only=bool(row["EarlyOnly"]),
        )
    return aid_types


def summarize_allocation_plan(
    df: pd.DataFrame,
    allocations: pd.DataFrame,
    aid_types: dict[str, AidTypeConfig],
    config: ModelConfig,
    *,
    label: str,
    status: str,
    objective_value: float | None,
    solver_name: str | None = None,
    build_time_seconds: float = np.nan,
    solve_time_seconds: float = np.nan,
    total_runtime_seconds: float = np.nan,
) -> dict[str, Any]:
    """
    Build comparable summary tables for optimized and blanket allocations.
    """
    data = _prepare_input_df(df, group_column=config.group_column)
    budgets = {idx + 1: float(value) for idx, value in enumerate(config.budgets)}
    aid_meta = {
        name: {
            "Cost": float(cfg.cost),
            "BenefitWeight": float(cfg.benefit_weight),
            "CoveragePerUnit": float(cfg.coverage_per_unit),
        }
        for name, cfg in enabled_aid_types(aid_types).items()
    }

    high_vulnerability_mask = data["Vulnerability"] >= float(config.high_vulnerability_threshold)
    total_population = float(data["Population"].sum())

    if allocations.empty:
        allocations_enriched = pd.DataFrame(
            columns=[
                "Cell_ID",
                "Time_Step",
                "AidType",
                "UnitsAllocated",
                "x",
                "y",
                "Population",
                "Vulnerability",
                config.group_column,
                "NeedScore",
                "Spend",
                "CoverageEquivalent",
                "HighVulnerability",
            ]
        )
    else:
        allocations_enriched = allocations.copy()
        allocations_enriched = allocations_enriched.rename(columns={"Allocation": "UnitsAllocated"})
        allocations_enriched = allocations_enriched.merge(
            data[
                [
                    "Cell_ID",
                    "x",
                    "y",
                    "Population",
                    "Vulnerability",
                    config.group_column,
                    "NeedScore",
                ]
            ],
            on="Cell_ID",
            how="left",
        )
        allocations_enriched["AidType"] = allocations_enriched["AidType"].astype(str)
        allocations_enriched["UnitsAllocated"] = pd.to_numeric(
            allocations_enriched["UnitsAllocated"], errors="coerce"
        ).fillna(0.0)
        allocations_enriched["Spend"] = allocations_enriched.apply(
            lambda row: row["UnitsAllocated"] * aid_meta[row["AidType"]]["Cost"],
            axis=1,
        )
        allocations_enriched["CoverageEquivalent"] = allocations_enriched.apply(
            lambda row: row["UnitsAllocated"] * aid_meta[row["AidType"]]["CoveragePerUnit"],
            axis=1,
        )
        allocations_enriched["HighVulnerability"] = allocations_enriched["Vulnerability"] >= float(
            config.high_vulnerability_threshold
        )
        allocations_enriched = allocations_enriched.loc[
            allocations_enriched["UnitsAllocated"] > 1e-9
        ].copy()

    cell_summary = data[
        ["Cell_ID", "x", "y", "Population", "Vulnerability", config.group_column]
    ].copy()
    if allocations_enriched.empty:
        cell_summary["AllocatedSpend"] = 0.0
        cell_summary["CoverageEquivalent"] = 0.0
        cell_summary["UnitsAllocated"] = 0.0
    else:
        by_cell = allocations_enriched.groupby("Cell_ID", as_index=False).agg(
            AllocatedSpend=("Spend", "sum"),
            CoverageEquivalent=("CoverageEquivalent", "sum"),
            UnitsAllocated=("UnitsAllocated", "sum"),
        )
        cell_summary = cell_summary.merge(by_cell, on="Cell_ID", how="left")
        for column in ["AllocatedSpend", "CoverageEquivalent", "UnitsAllocated"]:
            cell_summary[column] = pd.to_numeric(cell_summary[column], errors="coerce").fillna(0.0)

    cell_summary["HighVulnerability"] = (
        cell_summary["Vulnerability"] >= float(config.high_vulnerability_threshold)
    )
    cell_summary["CappedCoverageEquivalent"] = np.minimum(
        cell_summary["CoverageEquivalent"],
        float(config.coverage_cap_ratio) * cell_summary["Population"],
    )
    total_coverage_equivalent = float(cell_summary["CoverageEquivalent"].sum())
    total_capped_coverage = float(cell_summary["CappedCoverageEquivalent"].sum())
    high_vulnerability_capped_coverage = float(
        cell_summary.loc[cell_summary["HighVulnerability"], "CappedCoverageEquivalent"].sum()
    )
    targeting_correlation = _safe_pearson_corr(
        cell_summary["AllocatedSpend"],
        cell_summary["Vulnerability"],
    )

    time_index = pd.DataFrame({"Time_Step": sorted(budgets)})
    time_summary = (
        allocations_enriched.groupby("Time_Step", as_index=False)
        .agg(
            TotalUnits=("UnitsAllocated", "sum"),
            TotalSpend=("Spend", "sum"),
            CoverageEquivalent=("CoverageEquivalent", "sum"),
        )
        if not allocations_enriched.empty
        else pd.DataFrame(columns=["Time_Step", "TotalUnits", "TotalSpend", "CoverageEquivalent"])
    )
    time_summary = time_index.merge(time_summary, on="Time_Step", how="left")
    for column in ["TotalUnits", "TotalSpend", "CoverageEquivalent"]:
        time_summary[column] = pd.to_numeric(time_summary[column], errors="coerce").fillna(0.0)
    time_summary["Budget"] = time_summary["Time_Step"].map(budgets)
    time_summary["BudgetUtilization"] = np.where(
        time_summary["Budget"] > 0.0,
        time_summary["TotalSpend"] / time_summary["Budget"],
        0.0,
    )
    if not allocations_enriched.empty:
        hv_by_time = (
            allocations_enriched.loc[allocations_enriched["HighVulnerability"]]
            .groupby("Time_Step", as_index=False)["Spend"]
            .sum()
            .rename(columns={"Spend": "HighVulnerabilitySpend"})
        )
        time_summary = time_summary.merge(hv_by_time, on="Time_Step", how="left")
    else:
        time_summary["HighVulnerabilitySpend"] = 0.0
    time_summary["HighVulnerabilitySpend"] = time_summary["HighVulnerabilitySpend"].fillna(0.0)
    time_summary["HighVulnerabilitySpendShare"] = np.where(
        time_summary["TotalSpend"] > 0.0,
        time_summary["HighVulnerabilitySpend"] / time_summary["TotalSpend"],
        0.0,
    )

    aid_summary = (
        allocations_enriched.groupby("AidType", as_index=False)
        .agg(
            TotalUnits=("UnitsAllocated", "sum"),
            TotalSpend=("Spend", "sum"),
            CoverageEquivalent=("CoverageEquivalent", "sum"),
        )
        if not allocations_enriched.empty
        else pd.DataFrame(columns=["AidType", "TotalUnits", "TotalSpend", "CoverageEquivalent"])
    )

    group_pop = data.groupby(config.group_column, as_index=False)["Population"].sum()
    group_need = data.groupby(config.group_column, as_index=False)["NeedScore"].sum()
    group_time_index = pd.MultiIndex.from_product(
        [
            sorted(data[config.group_column].astype(str).unique().tolist()),
            sorted(budgets),
        ],
        names=[config.group_column, "Time_Step"],
    ).to_frame(index=False)
    if allocations_enriched.empty:
        group_summary = group_time_index.copy()
        group_summary["AllocatedSpend"] = 0.0
    else:
        by_group_time = allocations_enriched.groupby([config.group_column, "Time_Step"], as_index=False).agg(
            AllocatedSpend=("Spend", "sum")
        )
        group_summary = group_time_index.merge(
            by_group_time,
            on=[config.group_column, "Time_Step"],
            how="left",
        )
        group_summary["AllocatedSpend"] = pd.to_numeric(
            group_summary["AllocatedSpend"], errors="coerce"
        ).fillna(0.0)

    group_summary = (
        group_summary.merge(
            group_pop.rename(columns={"Population": "GroupPopulation"}),
            on=config.group_column,
            how="left",
        )
        .merge(
            group_need.rename(columns={"NeedScore": "GroupNeedScore"}),
            on=config.group_column,
            how="left",
        )
    )
    group_summary["EquityMetric"] = group_summary.apply(
        lambda row: _group_metric_value(
            spend=row["AllocatedSpend"],
            population=row["GroupPopulation"],
            need_score=row["GroupNeedScore"],
            equity_mode=config.equity_mode,
        ),
        axis=1,
    )
    group_summary["EquityMode"] = config.equity_mode

    fairness_summary = (
        group_summary.groupby("Time_Step", as_index=False)
        .agg(
            MinEquityMetric=("EquityMetric", "min"),
            MaxEquityMetric=("EquityMetric", "max"),
        )
        if not group_summary.empty
        else pd.DataFrame(columns=["Time_Step", "MinEquityMetric", "MaxEquityMetric"])
    )
    if not fairness_summary.empty:
        fairness_summary["EquityGap"] = (
            fairness_summary["MaxEquityMetric"] - fairness_summary["MinEquityMetric"]
        )
        fairness_summary["EquityMode"] = config.equity_mode

    total_spend = float(time_summary["TotalSpend"].sum()) if not time_summary.empty else 0.0
    total_budget = float(sum(config.budgets))
    high_vulnerability_spend = float(time_summary["HighVulnerabilitySpend"].sum()) if not time_summary.empty else 0.0
    high_vulnerability_population = float(data.loc[high_vulnerability_mask, "Population"].sum())

    summary = {
        "label": label,
        "status": status,
        "objective_value": objective_value,
        "solver_name": solver_name,
        "n_cells": int(len(data)),
        "n_groups": int(data[config.group_column].nunique()),
        "n_aid_types": int(len(aid_meta)),
        "n_time_periods": int(len(config.budgets)),
        "total_budget": total_budget,
        "total_spend": total_spend,
        "budget_utilization": (total_spend / total_budget) if total_budget > 0.0 else 0.0,
        "total_coverage_equivalent": total_coverage_equivalent,
        "total_capped_coverage": total_capped_coverage,
        "coverage_rate": (total_capped_coverage / total_population) if total_population > 0.0 else 0.0,
        "high_vulnerability_coverage_rate": (
            high_vulnerability_capped_coverage / high_vulnerability_population
            if high_vulnerability_population > 0.0
            else 0.0
        ),
        "targeting_correlation": targeting_correlation,
        "high_vulnerability_threshold": float(config.high_vulnerability_threshold),
        "high_vulnerability_population": high_vulnerability_population,
        "high_vulnerability_spend": high_vulnerability_spend,
        "high_vulnerability_spend_share": (
            high_vulnerability_spend / total_spend if total_spend > 0.0 else 0.0
        ),
        "budget_mode": config.budget_mode,
        "equity_mode": config.equity_mode,
        "equity_tolerance": float(config.equity_tolerance),
        "gamma": float(config.high_vulnerability_budget_share),
        "build_time_seconds": float(build_time_seconds),
        "solve_time_seconds": float(solve_time_seconds),
        "total_runtime_seconds": float(total_runtime_seconds),
    }

    return {
        "input_data": data,
        "allocations": allocations_enriched,
        "time_summary": time_summary,
        "aid_summary": aid_summary,
        "group_summary": group_summary,
        "fairness_summary": fairness_summary,
        "cell_coverage": cell_summary,
        "cell_summary": cell_summary,
        "summary": summary,
    }


def run_optimization(
    df: pd.DataFrame,
    aid_types: dict[str, AidTypeConfig],
    config: ModelConfig,
) -> dict[str, Any]:
    """
    Solve the simplified allocation model.

    Modeling choices implemented here:
    - Budget mode is explicit: `at_most` or `exact`.
    - Equity uses cost-weighted group allocations by default.
    - Per-capita spend is the default fairness basis.
    - The high-vulnerability rule uses a spend-share parameter `gamma`.
    - Coverage uses `coverage_per_unit`, not the objective weight.
    - Early-only aid is handled with time-dependent bounds rather than a
      separate constraint family.
    """
    t0 = perf_counter()
    if pyo is None:
        raise ImportError(
            "Pyomo is not installed. Install pyomo and a MILP solver before running the optimizer."
        )

    data = _prepare_input_df(df, group_column=config.group_column)
    active_aid_types = enabled_aid_types(aid_types)
    time_weights = _time_weights(config)

    if config.budget_mode not in {"at_most", "exact"}:
        raise ValueError("budget_mode must be either 'at_most' or 'exact'.")
    if config.equity_mode not in {"none", "absolute_spend", "per_capita_spend", "per_need_spend"}:
        raise ValueError(
            "equity_mode must be one of: none, absolute_spend, per_capita_spend, per_need_spend."
        )
    if not 0.0 <= float(config.high_vulnerability_budget_share) <= 1.0:
        raise ValueError("high_vulnerability_budget_share must be between 0 and 1.")
    if float(config.coverage_cap_ratio) < 0.0:
        raise ValueError("coverage_cap_ratio must be nonnegative.")

    budgets = {idx + 1: float(value) for idx, value in enumerate(config.budgets)}
    aid_names = list(active_aid_types)
    real_aid = {name for name, cfg in active_aid_types.items() if not cfg.is_integer}
    integer_aid = {name for name, cfg in active_aid_types.items() if cfg.is_integer}

    cell_ids = data["Cell_ID"].astype(int).tolist()
    groups = sorted(data[config.group_column].astype(str).unique().tolist())
    group_pairs = list(combinations(groups, 2))

    populations = data.set_index("Cell_ID")["Population"].astype(float).to_dict()
    vulnerabilities = data.set_index("Cell_ID")["Vulnerability"].astype(float).to_dict()
    need_scores = data.set_index("Cell_ID")["NeedScore"].astype(float).to_dict()
    cell_to_group = data.set_index("Cell_ID")[config.group_column].astype(str).to_dict()
    group_population = data.groupby(config.group_column)["Population"].sum().astype(float).to_dict()
    group_need = data.groupby(config.group_column)["NeedScore"].sum().astype(float).to_dict()
    high_vulnerability_cells = set(
        data.loc[data["Vulnerability"] >= float(config.high_vulnerability_threshold), "Cell_ID"].astype(int).tolist()
    )

    cost = {name: float(cfg.cost) for name, cfg in active_aid_types.items()}
    benefit_weight = {name: float(cfg.benefit_weight) for name, cfg in active_aid_types.items()}
    coverage = {name: float(cfg.coverage_per_unit) for name, cfg in active_aid_types.items()}

    model = pyo.ConcreteModel(name="AidAllocationOptimizer")
    model.I = pyo.Set(initialize=cell_ids, ordered=True)
    model.K = pyo.Set(initialize=aid_names, ordered=True)
    model.K_real = pyo.Set(initialize=sorted(real_aid), ordered=True)
    model.K_int = pyo.Set(initialize=sorted(integer_aid), ordered=True)
    model.T = pyo.Set(initialize=sorted(budgets), ordered=True)
    model.G = pyo.Set(initialize=groups, ordered=True)
    model.PairIndex = pyo.Set(initialize=group_pairs, dimen=2)

    def _bounds(_model, i, k, t):
        cfg = active_aid_types[str(k)]
        if cfg.early_only and int(t) > 1:
            return 0.0, 0.0
        lb = max(0.0, float(cfg.min_alloc))
        ub = max(lb, float(cfg.max_alloc))
        return lb, ub

    model.x_real = pyo.Var(model.I, model.K_real, model.T, domain=pyo.NonNegativeReals, bounds=_bounds)
    model.x_int = pyo.Var(model.I, model.K_int, model.T, domain=pyo.NonNegativeIntegers, bounds=_bounds)

    def _x(i: int, k: str, t: int):
        if k in real_aid:
            return model.x_real[i, k, t]
        return model.x_int[i, k, t]

    def _budget_rule(_model, t):
        spend = sum(cost[k] * _x(i, k, t) for i in model.I for k in model.K)
        if config.budget_mode == "exact":
            return spend == budgets[int(t)]
        return spend <= budgets[int(t)]

    model.budget_constraint = pyo.Constraint(model.T, rule=_budget_rule)

    def _capacity_rule(_model, k):
        capacity = active_aid_types[str(k)].capacity
        if capacity is None:
            return pyo.Constraint.Skip
        return sum(_x(i, k, t) for i in model.I for t in model.T) <= float(capacity)

    model.capacity_constraint = pyo.Constraint(model.K, rule=_capacity_rule)

    def _coverage_cap_rule(_model, i):
        return sum(coverage[k] * _x(i, k, t) for k in model.K for t in model.T) <= (
            float(config.coverage_cap_ratio) * float(populations[int(i)])
        )

    model.coverage_cap_constraint = pyo.Constraint(model.I, rule=_coverage_cap_rule)

    if float(config.high_vulnerability_budget_share) > 0.0 and high_vulnerability_cells:
        def _high_vulnerability_rule(_model, t):
            hv_spend = sum(
                cost[k] * _x(i, k, t)
                for i in model.I
                if int(i) in high_vulnerability_cells
                for k in model.K
            )
            # Under exact budget mode this is equivalent to a minimum spend-share rule.
            # Under at-most mode it acts as a protected spend floor for high-vulnerability areas.
            return hv_spend >= float(config.high_vulnerability_budget_share) * budgets[int(t)]

        model.high_vulnerability_constraint = pyo.Constraint(model.T, rule=_high_vulnerability_rule)

    def _group_spend_rule(_model, g, t):
        return sum(
            cost[k] * _x(i, k, t)
            for i in model.I
            if cell_to_group[int(i)] == str(g)
            for k in model.K
        )

    model.group_spend = pyo.Expression(model.G, model.T, rule=_group_spend_rule)

    def _group_metric(g: str, t: int):
        if config.equity_mode == "absolute_spend":
            return model.group_spend[g, t]
        if config.equity_mode == "per_capita_spend":
            return model.group_spend[g, t] / max(float(group_population[str(g)]), 1e-9)
        if config.equity_mode == "per_need_spend":
            return model.group_spend[g, t] / max(float(group_need[str(g)]), 1e-9)
        raise ValueError(f"Unsupported equity mode: {config.equity_mode}")

    if config.equity_mode != "none" and group_pairs:
        def _equity_upper_rule(_model, g, h, t):
            return _group_metric(g, t) - _group_metric(h, t) <= float(config.equity_tolerance)

        def _equity_lower_rule(_model, g, h, t):
            return _group_metric(g, t) - _group_metric(h, t) >= -float(config.equity_tolerance)

        model.equity_upper = pyo.Constraint(model.PairIndex, model.T, rule=_equity_upper_rule)
        model.equity_lower = pyo.Constraint(model.PairIndex, model.T, rule=_equity_lower_rule)

    def _objective_rule(_model):
        return sum(
            benefit_weight[k]
            * float(vulnerabilities[int(i)])
            * float(populations[int(i)])
            * float(time_weights[int(t) - 1])
            * _x(i, k, t)
            for i in model.I
            for k in model.K
            for t in model.T
        )

    model.objective = pyo.Objective(rule=_objective_rule, sense=pyo.maximize)

    build_time_seconds = perf_counter() - t0
    solver, actual_solver_name = _build_solver(
        solver_name=config.solver_name,
        time_limit=config.solver_time_limit_seconds,
        stream_solver=config.stream_solver,
    )

    solve_start = perf_counter()
    try:
        results = solver.solve(model, tee=config.stream_solver)
    except RuntimeError as exc:
        error_text = str(exc).lower()
        if not (
            hasattr(solver, "config")
            and hasattr(solver.config, "load_solution")
            and "no solution can be loaded" in error_text
        ):
            raise

        try:
            results = solver.solve(
                model,
                tee=config.stream_solver,
                load_solutions=False,
            )
        except TypeError:
            solver.config.load_solution = False
            results = solver.solve(model, tee=config.stream_solver)
    solve_time_seconds = perf_counter() - solve_start
    total_runtime_seconds = perf_counter() - t0

    solver_status, termination_condition = _extract_solver_status(results)

    allocation_rows: list[dict[str, Any]] = []
    for i in model.I:
        for k in model.K:
            for t in model.T:
                value = pyo.value(_x(int(i), str(k), int(t)), exception=False)
                value = 0.0 if value is None else float(value)
                if value <= 1e-9:
                    continue
                allocation_rows.append(
                    {
                        "Cell_ID": int(i),
                        "Time_Step": int(t),
                        "AidType": str(k),
                        "UnitsAllocated": value,
                    }
                )

    allocations = pd.DataFrame(allocation_rows)
    objective_value = pyo.value(model.objective, exception=False)
    if objective_value is None:
        objective_value = getattr(results, "best_feasible_objective", None)
    objective_value = None if objective_value is None else float(objective_value)

    result = summarize_allocation_plan(
        df=data,
        allocations=allocations,
        aid_types=active_aid_types,
        config=config,
        label="Optimized",
        status=termination_condition,
        objective_value=objective_value,
        solver_name=actual_solver_name,
        build_time_seconds=build_time_seconds,
        solve_time_seconds=solve_time_seconds,
        total_runtime_seconds=total_runtime_seconds,
    )
    result["summary"]["solver_status"] = solver_status
    return result
