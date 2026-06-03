from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd


def _blank_chart(title: str) -> alt.Chart:
    return (
        alt.Chart(pd.DataFrame({"x": [], "y": []}))
        .mark_point()
        .encode(x="x:Q", y="y:Q")
        .properties(title=title, width=600, height=320)
    )


def _map_scales(df: pd.DataFrame) -> tuple[alt.Scale, alt.Scale, int]:
    x_min, x_max = df["x"].min(), df["x"].max()
    y_min, y_max = df["y"].min(), df["y"].max()
    x_span = max(float(x_max - x_min), 1e-9)
    y_span = max(float(y_max - y_min), 1e-9)
    aspect_ratio = y_span / x_span
    width = 520
    height = max(int(width * aspect_ratio), 260)
    x_scale = alt.Scale(domain=[x_min - 0.02 * x_span, x_max + 0.02 * x_span], nice=False)
    y_scale = alt.Scale(domain=[y_min - 0.02 * y_span, y_max + 0.02 * y_span], nice=False)
    return x_scale, y_scale, height


def build_histogram(
    df: pd.DataFrame,
    column: str,
    color: str,
    bins: int = 30,
    title: str = "Histogram",
) -> alt.Chart:
    """
    Build a histogram for one numeric dataframe column.
    """

    if df.empty or column not in df.columns:
        return _blank_chart(title)

    return (
        alt.Chart(df)
        .mark_bar(color=color)
        .encode(
            x=alt.X(f"{column}:Q", bin=alt.Bin(maxbins=bins), title=column),
            y=alt.Y("count():Q", title="Cells"),
            tooltip=[alt.Tooltip("count():Q", title="Cells")],
        )
        .properties(title=title, width=420, height=280)
    )


def build_vulnerability_map(df: pd.DataFrame) -> alt.Chart:
    """
    Draw the simulated vulnerability field on the cell grid.
    """

    required = {"x", "y", "Vulnerability"}
    if df.empty or not required.issubset(df.columns):
        return _blank_chart("Vulnerability map")

    plot_df = df.copy()
    plot_df["VulnerabilityPct"] = 100.0 * plot_df["Vulnerability"]
    x_scale, y_scale, height = _map_scales(plot_df)

    return (
        alt.Chart(plot_df)
        .mark_square(size=36)
        .encode(
            x=alt.X("x:Q", title="Longitude / x", scale=x_scale),
            y=alt.Y("y:Q", title="Latitude / y", scale=y_scale),
            color=alt.Color(
                "VulnerabilityPct:Q",
                title="Vulnerability (%)",
                scale=alt.Scale(domain=[0, 100], scheme="oranges"),
            ),
            tooltip=[
                alt.Tooltip("Cell_ID:N", title="Cell"),
                alt.Tooltip("Population:Q", format=",.0f", title="Population"),
                alt.Tooltip("VulnerabilityPct:Q", format=".1f", title="Vulnerability (%)"),
                alt.Tooltip("Group:N", title="Group"),
            ],
        )
        .properties(title="Purba Medinipur vulnerability surface", width=520, height=height)
    )


def build_allocation_map(df: pd.DataFrame, title: str) -> alt.Chart:
    """
    Draw allocated units on the cell grid.
    """

    required = {"x", "y", "UnitsAllocated"}
    if df.empty or not required.issubset(df.columns):
        return _blank_chart(title)

    plot_df = df.copy()
    x_scale, y_scale, height = _map_scales(plot_df)

    return (
        alt.Chart(plot_df)
        .mark_square(size=36)
        .encode(
            x=alt.X("x:Q", title="Longitude / x", scale=x_scale),
            y=alt.Y("y:Q", title="Latitude / y", scale=y_scale),
            color=alt.Color(
                "UnitsAllocated:Q",
                title="Allocated units",
                scale=alt.Scale(scheme="blues"),
            ),
            tooltip=[
                alt.Tooltip("Cell_ID:N", title="Cell"),
                alt.Tooltip("UnitsAllocated:Q", format=",.2f", title="Units"),
                alt.Tooltip("Population:Q", format=",.0f", title="Population"),
                alt.Tooltip("VulnerabilityPct:Q", format=".1f", title="Vulnerability (%)"),
            ],
        )
        .properties(title=title, width=520, height=height)
    )


def build_time_step_allocation_chart(df: pd.DataFrame) -> alt.Chart:
    """
    Summarize allocated units by phase and aid type.
    """

    required = {"Time_Step", "AidType", "UnitsAllocated"}
    if df.empty or not required.issubset(df.columns):
        return _blank_chart("Allocation by time step")

    summary = (
        df.groupby(["Time_Step", "AidType"], as_index=False)["UnitsAllocated"]
        .sum()
        .sort_values(["Time_Step", "AidType"])
    )
    return (
        alt.Chart(summary)
        .mark_bar()
        .encode(
            x=alt.X("Time_Step:O", title="Time step"),
            y=alt.Y("UnitsAllocated:Q", title="Allocated units"),
            color=alt.Color("AidType:N", title="Aid type"),
            tooltip=[
                alt.Tooltip("Time_Step:O", title="Time step"),
                alt.Tooltip("AidType:N", title="Aid type"),
                alt.Tooltip("UnitsAllocated:Q", format=",.2f", title="Units"),
            ],
        )
        .properties(title="Allocated units by time step", width=620, height=320)
    )


def build_group_allocation_chart(df: pd.DataFrame) -> alt.Chart:
    """
    Summarize cost-weighted allocations across groups.
    """

    required = {"Time_Step", "Group", "AllocatedSpend"}
    if df.empty or not required.issubset(df.columns):
        return _blank_chart("Group allocation")

    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Group:N", title="Group"),
            y=alt.Y("AllocatedSpend:Q", title="Allocated spend"),
            color=alt.Color("Time_Step:O", title="Time step"),
            tooltip=[
                alt.Tooltip("Group:N", title="Group"),
                alt.Tooltip("Time_Step:O", title="Time step"),
                alt.Tooltip("AllocatedSpend:Q", format=",.2f", title="Spend"),
                alt.Tooltip("EquityMetric:Q", format=",.4f", title="Fairness metric"),
            ],
        )
        .properties(title="Cost-weighted group allocation", width=620, height=320)
    )


def build_aid_type_summary_charts(df: pd.DataFrame) -> dict[str, alt.Chart]:
    """
    Build unit, spend, and coverage-equivalent charts by aid type.
    """

    required = {"AidType", "UnitsAllocated", "Spend", "CoverageEquivalent"}
    if df.empty or not required.issubset(df.columns):
        blank = _blank_chart("Aid summary")
        return {"units_chart": blank, "spend_chart": blank, "coverage_chart": blank}

    summary = (
        df.groupby("AidType", as_index=False)
        .agg(
            UnitsAllocated=("UnitsAllocated", "sum"),
            Spend=("Spend", "sum"),
            CoverageEquivalent=("CoverageEquivalent", "sum"),
        )
        .sort_values("AidType")
    )

    units_chart = (
        alt.Chart(summary)
        .mark_bar()
        .encode(
            x=alt.X("AidType:N", title="Aid type"),
            y=alt.Y("UnitsAllocated:Q", title="Units"),
            tooltip=["AidType:N", alt.Tooltip("UnitsAllocated:Q", format=",.2f")],
        )
        .properties(title="Units by aid type", width=260, height=280)
    )
    spend_chart = (
        alt.Chart(summary)
        .mark_bar()
        .encode(
            x=alt.X("AidType:N", title="Aid type"),
            y=alt.Y("Spend:Q", title="Spend"),
            tooltip=["AidType:N", alt.Tooltip("Spend:Q", format=",.2f")],
        )
        .properties(title="Spend by aid type", width=260, height=280)
    )
    coverage_chart = (
        alt.Chart(summary)
        .mark_bar()
        .encode(
            x=alt.X("AidType:N", title="Aid type"),
            y=alt.Y("CoverageEquivalent:Q", title="Coverage-equivalent people"),
            tooltip=["AidType:N", alt.Tooltip("CoverageEquivalent:Q", format=",.2f")],
        )
        .properties(title="Coverage-equivalent by aid type", width=260, height=280)
    )

    return {
        "units_chart": units_chart,
        "spend_chart": spend_chart,
        "coverage_chart": coverage_chart,
    }


def build_policy_comparison_chart(df: pd.DataFrame) -> alt.Chart:
    """
    Compare aggregate coverage between allocation policies.
    """

    required = {"Policy", "CoverageRate"}
    if df.empty or not required.issubset(df.columns):
        return _blank_chart("Policy comparison")

    plot_df = df.copy()
    plot_df["CoverageRatePct"] = 100.0 * plot_df["CoverageRate"]

    return (
        alt.Chart(plot_df)
        .mark_bar()
        .encode(
            x=alt.X("Policy:N", title="Policy"),
            y=alt.Y("CoverageRatePct:Q", title="Coverage rate (%)"),
            color=alt.Color("Policy:N", legend=None),
            tooltip=[
                alt.Tooltip("Policy:N", title="Policy"),
                alt.Tooltip("CoverageRatePct:Q", format=".2f", title="Coverage rate (%)"),
                alt.Tooltip("BudgetUtilization:Q", format=".2%", title="Budget utilization"),
                alt.Tooltip("HighVulnerabilitySpendShare:Q", format=".2%", title="High-vulnerability spend share"),
            ],
        )
        .properties(title="Optimized vs blanket comparison", width=560, height=300)
    )


def build_policy_metric_facets(df: pd.DataFrame) -> alt.Chart:
    """
    Compare policies across the main reporting metrics.
    """

    required = {
        "Policy",
        "HighVulnerabilityCoverageRate",
        "TargetingCorrelation",
        "HighVulnerabilitySpendShare",
    }
    if df.empty or not required.issubset(df.columns):
        return _blank_chart("Policy metrics")

    plot_df = df.copy()
    plot_df["HV coverage (%)"] = 100.0 * plot_df["HighVulnerabilityCoverageRate"]
    plot_df["HV spend share (%)"] = 100.0 * plot_df["HighVulnerabilitySpendShare"]
    plot_df["Targeting correlation"] = plot_df["TargetingCorrelation"]

    long_df = plot_df.melt(
        id_vars=["Policy"],
        value_vars=["HV coverage (%)", "Targeting correlation", "HV spend share (%)"],
        var_name="Metric",
        value_name="Value",
    )

    return (
        alt.Chart(long_df)
        .mark_bar()
        .encode(
            x=alt.X("Policy:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Value:Q", title=None),
            color=alt.Color("Policy:N", legend=None),
            tooltip=[
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("Policy:N", title="Policy"),
                alt.Tooltip("Value:Q", format=",.3f", title="Value"),
            ],
            column=alt.Column(
                "Metric:N",
                header=alt.Header(title=None, labelFontSize=12, labelFontWeight="bold"),
            ),
        )
        .properties(title="Policy comparison across key metrics", width=220, height=260)
        .resolve_scale(y="independent")
    )


def build_policy_metric_chart(
    df: pd.DataFrame,
    value_column: str,
    *,
    title: str,
    y_title: str,
    percent: bool = False,
) -> alt.Chart:
    """
    Build a single-metric policy comparison chart.
    """

    required = {"Policy", value_column}
    if df.empty or not required.issubset(df.columns):
        return _blank_chart(title)

    plot_df = df[["Policy", value_column]].copy()
    plot_df["DisplayValue"] = pd.to_numeric(plot_df[value_column], errors="coerce").fillna(0.0)
    if percent:
        plot_df["DisplayValue"] = 100.0 * plot_df["DisplayValue"]

    return (
        alt.Chart(plot_df)
        .mark_bar(size=56)
        .encode(
            x=alt.X("Policy:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("DisplayValue:Q", title=y_title),
            color=alt.Color("Policy:N", legend=None),
            tooltip=[
                alt.Tooltip("Policy:N", title="Policy"),
                alt.Tooltip("DisplayValue:Q", format=",.2f", title=y_title),
            ],
        )
        .properties(title=title, width=280, height=260)
    )


def build_budget_sensitivity_chart(df: pd.DataFrame) -> alt.Chart:
    """
    Plot the effect of the selected budget mode.
    """

    required = {"BudgetMode", "ObjectiveValue"}
    if df.empty or not required.issubset(df.columns):
        return _blank_chart("Budget sensitivity")

    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("BudgetMode:N", title="Budget mode"),
            y=alt.Y("ObjectiveValue:Q", title="Objective value"),
            tooltip=[
                alt.Tooltip("BudgetMode:N", title="Budget mode"),
                alt.Tooltip("ObjectiveValue:Q", format=",.4f", title="Objective"),
                alt.Tooltip("TotalSpend:Q", format=",.2f", title="Spend"),
                alt.Tooltip("CoverageRate:Q", format=".2%", title="Coverage rate"),
            ],
        )
        .properties(title="Sensitivity to budget mode", width=560, height=300)
    )


def build_scenario_chart(df: pd.DataFrame) -> alt.Chart:
    """
    Plot scenario stress-test objective values.
    """

    required = {"Scenario", "ObjectiveValue"}
    if df.empty or not required.issubset(df.columns):
        return _blank_chart("Scenario stress test")

    return (
        alt.Chart(df)
        .mark_bar(color="#4C78A8")
        .encode(
            x=alt.X("Scenario:N", title="Scenario"),
            y=alt.Y("ObjectiveValue:Q", title="Objective value"),
            tooltip=[
                alt.Tooltip("Scenario:N", title="Scenario"),
                alt.Tooltip("ObjectiveValue:Q", format=",.4f", title="Objective"),
                alt.Tooltip("CoverageRate:Q", format=".2%", title="Coverage rate"),
                alt.Tooltip("RuntimeSeconds:Q", format=",.2f", title="Runtime (s)"),
            ],
        )
        .properties(title="Scenario stress-test objective values", width=620, height=300)
    )


def build_runtime_chart(df: pd.DataFrame) -> alt.Chart:
    """
    Plot runtime as the number of cells increases.
    """

    required = {"Cells", "RuntimeSeconds"}
    if df.empty or not required.issubset(df.columns):
        return _blank_chart("Runtime benchmark")

    return (
        alt.Chart(df)
        .mark_line(point=True, color="#1B9E77")
        .encode(
            x=alt.X("Cells:Q", title="Cells"),
            y=alt.Y("RuntimeSeconds:Q", title="End-to-end runtime (s)"),
            tooltip=[
                alt.Tooltip("Cells:Q", format=",.0f", title="Cells"),
                alt.Tooltip("RuntimeSeconds:Q", format=",.2f", title="Runtime (s)"),
                alt.Tooltip("SolveTimeSeconds:Q", format=",.2f", title="Solve time (s)"),
                alt.Tooltip("Status:N", title="Status"),
            ],
        )
        .properties(title="Runtime benchmark", width=620, height=300)
    )


def prepare_allocation_map_data(
    base_df: pd.DataFrame,
    allocations: pd.DataFrame,
    time_step: int,
    aid_type: str | None = None,
) -> pd.DataFrame:
    """
    Merge allocation totals back onto the base cell grid for mapping.
    """

    if allocations.empty:
        out = base_df[["Cell_ID", "x", "y", "Population", "Vulnerability"]].copy()
        out["UnitsAllocated"] = 0.0
        out["VulnerabilityPct"] = 100.0 * out["Vulnerability"]
        return out

    plot_alloc = allocations.loc[allocations["Time_Step"] == int(time_step)].copy()
    if aid_type and aid_type != "All":
        plot_alloc = plot_alloc.loc[plot_alloc["AidType"] == aid_type].copy()

    grouped = (
        plot_alloc.groupby("Cell_ID", as_index=False)["UnitsAllocated"]
        .sum()
        .merge(base_df[["Cell_ID", "x", "y", "Population", "Vulnerability"]], on="Cell_ID", how="right")
        .fillna({"UnitsAllocated": 0.0})
    )
    grouped["VulnerabilityPct"] = 100.0 * grouped["Vulnerability"]
    return grouped
