from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from optimization_module import (
    AidTypeConfig,
    ModelConfig,
    clone_aid_types,
    enabled_aid_types,
    run_optimization,
    summarize_allocation_plan,
)
from simulation_module import simulate_scenarios


def _proportional_with_caps(
    weights: np.ndarray,
    total_units: float,
    caps: np.ndarray,
) -> np.ndarray:
    """
    Allocate a scalar total across cells proportionally while respecting caps.
    """
    total_units = max(float(total_units), 0.0)
    caps = np.maximum(np.asarray(caps, dtype=float), 0.0)
    if total_units <= 1e-12 or caps.sum() <= 1e-12:
        return np.zeros_like(caps, dtype=float)

    weights = np.asarray(weights, dtype=float)
    if np.all(weights <= 0.0):
        weights = np.ones_like(weights, dtype=float)

    alloc = np.zeros_like(caps, dtype=float)
    remaining = float(total_units)
    active = caps > 1e-12

    while remaining > 1e-9 and np.any(active):
        active_weights = weights[active]
        weight_sum = float(active_weights.sum())
        if weight_sum <= 1e-12:
            active_weights = np.ones_like(active_weights, dtype=float)
            weight_sum = float(active_weights.sum())

        proposal = remaining * active_weights / weight_sum
        active_indices = np.flatnonzero(active)
        accepted = np.minimum(proposal, caps[active_indices] - alloc[active_indices])
        gain = float(accepted.sum())
        if gain <= 1e-12:
            break

        alloc[active_indices] += accepted
        remaining -= gain
        active = (caps - alloc) > 1e-12

    return alloc


def _integerize_allocation(
    allocated_units: np.ndarray,
    target_units: float,
    caps: np.ndarray,
) -> np.ndarray:
    """
    Convert a fractional proportional allocation into an integer one while
    staying within cell caps.
    """
    floored = np.floor(allocated_units)
    remaining_units = max(int(np.floor(target_units) - floored.sum()), 0)
    residual = allocated_units - floored
    available = caps - floored

    if remaining_units <= 0:
        return floored

    ranked_idx = list(np.flatnonzero(available >= 1.0)[np.argsort(-residual[np.flatnonzero(available >= 1.0)])])
    if not ranked_idx:
        return floored

    cursor = 0
    while remaining_units > 0 and ranked_idx:
        idx = ranked_idx[cursor % len(ranked_idx)]
        if caps[idx] - floored[idx] >= 1.0:
            floored[idx] += 1.0
            remaining_units -= 1
        else:
            ranked_idx = [candidate for candidate in ranked_idx if caps[candidate] - floored[candidate] >= 1.0]
            if not ranked_idx:
                break
            cursor -= 1
        cursor += 1

    return floored


def run_blanket_allocation(
    df: pd.DataFrame,
    aid_types: dict[str, AidTypeConfig],
    config: ModelConfig,
) -> dict[str, Any]:
    """
    Build a transparent untargeted baseline.

    The blanket baseline follows the spirit of the original manuscript: a simple
    population-proportional rule that does not use vulnerability information.
    By default it allocates only the cash aid type when available.
    """
    data = df.copy().reset_index(drop=True)
    active_aid = enabled_aid_types(aid_types)
    weights = data["Population"].to_numpy(dtype=float)
    total_population = float(weights.sum())
    baseline_aid_name = "cash" if "cash" in active_aid else next(iter(active_aid))
    baseline_cfg = active_aid[baseline_aid_name]
    remaining_capacity = np.inf if baseline_cfg.capacity is None else float(baseline_cfg.capacity)
    rows: list[dict[str, Any]] = []

    for time_step, budget in enumerate(config.budgets, start=1):
        if baseline_cfg.early_only and time_step > 1:
            continue
        if remaining_capacity <= 1e-9:
            break

        if total_population <= 1e-12:
            allocated_units = np.zeros(len(data), dtype=float)
        else:
            target_units = min(float(budget) / float(baseline_cfg.cost), remaining_capacity)
            per_cell_cap = np.full(len(data), float(baseline_cfg.max_alloc), dtype=float)
            allocated_units = _proportional_with_caps(
                weights=weights,
                total_units=target_units,
                caps=per_cell_cap,
            )
            if baseline_cfg.is_integer:
                allocated_units = _integerize_allocation(
                    allocated_units=allocated_units,
                    target_units=target_units,
                    caps=per_cell_cap,
                )
            remaining_capacity -= float(allocated_units.sum())

        non_zero_idx = np.flatnonzero(allocated_units > 1e-9)
        for idx in non_zero_idx:
            rows.append(
                {
                    "Cell_ID": int(data.at[idx, "Cell_ID"]),
                    "Time_Step": int(time_step),
                    "AidType": baseline_aid_name,
                    "UnitsAllocated": float(allocated_units[idx]),
                }
            )

    allocations = pd.DataFrame(rows)
    return summarize_allocation_plan(
        df=data,
        allocations=allocations,
        aid_types=active_aid,
        config=config,
        label="Blanket baseline",
        status="constructed",
        objective_value=None,
        solver_name=None,
    )


def summarize_policy_results(results_by_label: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """
    Collect comparable headline metrics from multiple allocation policies.
    """

    rows = []
    for label, result in results_by_label.items():
        summary = result["summary"]
        fairness = result["fairness_summary"]
        rows.append(
            {
                "Policy": label,
                "Status": summary["status"],
                "ObjectiveValue": summary["objective_value"],
                "TotalSpend": summary["total_spend"],
                "BudgetUtilization": summary["budget_utilization"],
                "CoverageRate": summary["coverage_rate"],
                "HighVulnerabilityCoverageRate": summary["high_vulnerability_coverage_rate"],
                "TargetingCorrelation": summary["targeting_correlation"],
                "HighVulnerabilitySpendShare": summary["high_vulnerability_spend_share"],
                "MaxEquityGap": float(fairness["EquityGap"].max()) if not fairness.empty else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_budget_sensitivity(
    df: pd.DataFrame,
    aid_types: dict[str, AidTypeConfig],
    base_config: ModelConfig,
) -> pd.DataFrame:
    """
    Compare the two budget assumptions `<=` and `=`.
    """
    rows: list[dict[str, Any]] = []
    for mode in ("at_most", "exact"):
        config = replace(base_config, budget_mode=mode)
        result = run_optimization(df=df, aid_types=clone_aid_types(aid_types), config=config)
        summary = result["summary"]
        rows.append(
            {
                "BudgetMode": mode,
                "Status": summary["status"],
                "ObjectiveValue": summary["objective_value"],
                "TotalSpend": summary["total_spend"],
                "BudgetUtilization": summary["budget_utilization"],
                "CoverageRate": summary["coverage_rate"],
                "HighVulnerabilityCoverageRate": summary["high_vulnerability_coverage_rate"],
                "TargetingCorrelation": summary["targeting_correlation"],
                "HighVulnerabilitySpendShare": summary["high_vulnerability_spend_share"],
            }
        )
    return pd.DataFrame(rows)


def compare_optimized_vs_blanket(
    df: pd.DataFrame | None = None,
    aid_types: dict[str, AidTypeConfig] | None = None,
    config: ModelConfig | None = None,
    optimized_result: dict[str, Any] | None = None,
    blanket_result: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Return side-by-side metrics for optimized and blanket allocations.
    """

    if optimized_result is None:
        if df is None or aid_types is None or config is None:
            raise ValueError("df, aid_types, and config are required when optimized_result is not provided.")
        optimized_result = run_optimization(
            df=df,
            aid_types=clone_aid_types(aid_types),
            config=deepcopy(config),
        )

    if blanket_result is None:
        if df is None or aid_types is None or config is None:
            raise ValueError("df, aid_types, and config are required when blanket_result is not provided.")
        blanket_result = run_blanket_allocation(
            df=df,
            aid_types=clone_aid_types(aid_types),
            config=deepcopy(config),
        )

    return summarize_policy_results(
        {
            "Optimized": optimized_result,
            "Blanket": blanket_result,
        }
    )


def run_scenario_stress_test(
    df: pd.DataFrame,
    aid_types: dict[str, AidTypeConfig],
    config: ModelConfig,
    n_scenarios: int = 10,
    perturb_magnitude: float = 0.08,
    random_seed: int = 999,
) -> dict[str, Any]:
    """
    Re-solve the model over perturbed vulnerability fields.
    """
    scenario_defs = simulate_scenarios(
        df_base=df,
        n_scenarios=n_scenarios,
        perturb_magnitude=perturb_magnitude,
        random_seed=random_seed,
    )

    rows: list[dict[str, Any]] = []
    scenario_results: list[dict[str, Any]] = []
    for scenario in scenario_defs:
        result = run_optimization(
            df=scenario["df"],
            aid_types=clone_aid_types(aid_types),
            config=deepcopy(config),
        )
        summary = result["summary"]
        rows.append(
            {
                "Scenario": scenario["scenario_id"],
                "Status": summary["status"],
                "ObjectiveValue": summary["objective_value"],
                "HighVulnerabilityCoverageRate": summary["high_vulnerability_coverage_rate"],
                "TargetingCorrelation": summary["targeting_correlation"],
                "CoverageRate": summary["coverage_rate"],
                "BudgetUtilization": summary["budget_utilization"],
                "HighVulnerabilitySpendShare": summary["high_vulnerability_spend_share"],
                "RuntimeSeconds": summary["total_runtime_seconds"],
            }
        )
        scenario_results.append({"scenario_id": scenario["scenario_id"], "result": result})

    summary_df = pd.DataFrame(rows)
    return {
        "scenario_summary": summary_df,
        "scenario_results": scenario_results,
        "aggregate": {
            "mean_objective": float(summary_df["ObjectiveValue"].mean(skipna=True)) if not summary_df.empty else np.nan,
            "mean_coverage_rate": float(summary_df["CoverageRate"].mean(skipna=True)) if not summary_df.empty else np.nan,
            "mean_runtime_seconds": float(summary_df["RuntimeSeconds"].mean(skipna=True)) if not summary_df.empty else np.nan,
        },
    }
