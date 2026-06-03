from __future__ import annotations

import json
from dataclasses import asdict, replace
from hashlib import md5
from pathlib import Path

import pandas as pd
import streamlit as st

from comparison_module import (
    compare_optimized_vs_blanket,
    run_blanket_allocation,
    run_budget_sensitivity,
    run_scenario_stress_test,
)
from optimization_module import AidTypeConfig, ModelConfig, default_aid_types, run_optimization
from runtime_module import benchmark_runtime
from simulation_module import HazardConfig, SUPPORTED_SHAPES, simulate_vulnerability
from utils import (
    build_aid_type_summary_charts,
    build_allocation_map,
    build_budget_sensitivity_chart,
    build_group_allocation_chart,
    build_histogram,
    build_policy_metric_chart,
    build_runtime_chart,
    build_scenario_chart,
    build_time_step_allocation_chart,
    build_vulnerability_map,
    prepare_allocation_map_data,
)


BASE_DIR = Path(__file__).resolve().parent


APP_CSS = """
<style>
:root {
  --paper-line: #d8cfbf;
  --paper-ink: #17212b;
  --paper-muted: #5f6a76;
  --paper-accent: #1b5c73;
  --paper-soft: rgba(255, 252, 246, 0.88);
}

.stApp {
  background:
    radial-gradient(circle at top left, rgba(210, 226, 233, 0.62), transparent 28%),
    linear-gradient(180deg, #f3efe7 0%, #fbf8f2 28%, #ffffff 100%);
  color: var(--paper-ink);
}

.block-container {
  padding-top: 2rem;
  padding-bottom: 3rem;
  max-width: 1380px;
}

h1, h2, h3 {
  color: var(--paper-ink);
  letter-spacing: -0.02em;
}

div[data-testid="stMetric"] {
  background: var(--paper-soft);
  border: 1px solid var(--paper-line);
  border-radius: 16px;
  padding: 0.8rem 1rem;
}

div[data-testid="stMetric"] * {
  color: var(--paper-ink) !important;
}

div[data-testid="stMetricLabel"] {
  color: var(--paper-muted) !important;
}

.hero-card {
  background: linear-gradient(140deg, rgba(255,252,246,0.97), rgba(246,240,231,0.92));
  border: 1px solid var(--paper-line);
  border-radius: 24px;
  padding: 1.4rem 1.5rem;
  margin-bottom: 1rem;
  box-shadow: 0 12px 30px rgba(23, 33, 43, 0.05);
}

.hero-kicker {
  color: var(--paper-accent);
  font-size: 0.82rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin-bottom: 0.4rem;
}

.hero-copy {
  color: var(--paper-muted);
  max-width: 63rem;
  line-height: 1.6;
}

.plain-note {
  color: var(--paper-muted);
  font-size: 0.98rem;
  line-height: 1.65;
}

.soft-callout {
  background: rgba(232, 240, 246, 0.95);
  border: 1px solid rgba(169, 193, 209, 0.9);
  border-radius: 16px;
  padding: 0.95rem 1.1rem;
  color: #154d73;
  margin: 0.5rem 0 1rem 0;
  line-height: 1.55;
}

.brief-label {
  color: var(--paper-accent);
  font-size: 0.82rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  margin-bottom: 0.25rem;
}
</style>
"""


SOLVER_OPTIONS = {
    "HiGHS (recommended)": "appsi_highs",
    "CBC": "cbc",
    "GLPK": "glpk",
}

GROUP_OPTIONS = {
    "West-to-east bands": "x_bands",
    "South-to-north bands": "y_bands",
    "Four quadrants": "quadrants",
    "Population bands": "population_quantiles",
    "Vulnerability bands": "vulnerability_quantiles",
}

EQUITY_OPTIONS = {
    "Per-capita spend (recommended)": "per_capita_spend",
    "No fairness rule": "none",
    "Absolute spend": "absolute_spend",
    "Need-weighted spend": "per_need_spend",
}

HAZARD_LABELS = {
    "circular": "Circular hotspot",
    "elliptical": "Elliptical hotspot",
    "vertical_line": "Vertical band",
    "wavy_line": "Wavy band",
}

HAZARD_DESCRIPTIONS = {
    "circular": "A rounded hotspot that fades away from one or more centers.",
    "elliptical": "A stretched hotspot that affects a longer oval-shaped corridor.",
    "vertical_line": "A straight north-south band, useful when exposure is concentrated along one strip.",
    "wavy_line": "A curved band that mimics an irregular path such as a wind or storm track.",
}

HAZARD_DEFAULTS = {
    "circular": HazardConfig(shape="circular", n_centers=2, spread=0.12, ellipse_ratio=2.0),
    "elliptical": HazardConfig(shape="elliptical", n_centers=2, spread=0.10, ellipse_ratio=2.3),
    "vertical_line": HazardConfig(shape="vertical_line", n_centers=1, spread=0.10, ellipse_ratio=2.0),
    "wavy_line": HazardConfig(shape="wavy_line", n_centers=1, spread=0.08, ellipse_ratio=2.0),
}

AID_TITLES = {
    "cash": "Cash support",
    "seedlings": "Seedlings",
    "protective": "Protective kits",
}

AID_DESCRIPTIONS = {
    "cash": "Cash is the most flexible item. It usually scales easily and can fill small residual budget gaps.",
    "seedlings": "Seedlings are a more targeted agricultural input. They are counted in whole units and can be stock-limited.",
    "protective": "Protective kits are another targeted item. They are counted in whole units and often have tighter local caps.",
}


def _parse_budgets(raw: str, time_steps: int) -> list[float]:
    budgets = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if len(budgets) != int(time_steps):
        raise ValueError("The number of budgets must match the number of time steps.")
    return budgets


def _signature_payload(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _metric_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label=label, value=value, help=help_text)


def _note(text: str) -> None:
    st.markdown(f"<div class='plain-note'>{text}</div>", unsafe_allow_html=True)


def _callout(text: str) -> None:
    st.markdown(f"<div class='soft-callout'>{text}</div>", unsafe_allow_html=True)


def _section_intro(title: str, body: str) -> None:
    st.markdown(f"### {title}")
    _note(body)


def _render_intro() -> None:
    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-kicker">Purba Medinipur Decision Support</div>
          <h1 style="margin:0 0 0.35rem 0;">Aid Allocation Optimizer</h1>
          <div class="hero-copy">
            This app builds a synthetic hazard map on top of the real Purba Medinipur population grid,
            then compares a simple blanket policy with an optimization-based allocation plan. It is designed
            to show not just the answer, but also the trade-offs behind the answer.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_plain_english() -> None:
    st.markdown(
        """
        The app answers one practical planning question:
        **if money is limited, aid arrives in phases, and some places face higher risk than others,
        where should support go first?**

        This is not a forecasting tool and it is not a replacement for field judgment.
        It is a structured way to test how different policy choices change the map of support.
        """
    )
    _callout(
        "In practical terms, the app lets you move from a broad hazard story to a concrete allocation plan, "
        "then compare that plan with a very simple baseline that spreads money by population alone."
    )
    st.markdown(
        """
        #### What the app does

        1. It builds a synthetic vulnerability surface from a small set of hazard shapes.
        2. It overlays that surface on the real Purba Medinipur population grid.
        3. It solves for an aid plan that respects the rules you choose, such as budgets, fairness settings,
           item limits, and protection for the highest-risk cells.
        4. It compares that optimized plan with a blanket baseline, so you can see what targeting changes.

        #### What you are telling the app

        When you set the controls, you are giving the model a policy brief:

        - how many phases there are and how much money is available in each one
        - which aid items are available and how expensive they are
        - whether fairness across groups matters, and how strict that rule should be
        - whether the most exposed cells should be guaranteed a minimum share of spending
        - whether you want to reward acting earlier rather than later

        #### What comes back

        The outputs show four things:

        - the simulated vulnerability map
        - the optimized allocation plan
        - the blanket baseline for comparison
        - stress-test and runtime diagnostics, if you choose to run them

        #### How to read the results

        - If the optimized plan increases high-vulnerability coverage, the model is pushing more support toward
          the highest-risk cells.
        - If the high-vulnerability spend share rises, more money is reaching those cells.
        - If the fairness gap is small, the plan is staying closer to the equity rule you selected.
        - If stress-test results stay close together across scenarios, the plan is more robust to uncertainty.
        """
    )
    _note(
        "A good way to use the app is to start with the default settings, run one baseline case, and then "
        "change only one or two controls at a time. That makes it much easier to see which assumption is "
        "actually driving the result."
    )


def _render_model_math() -> None:
    _callout(
        "The model has one main job: send more support to cells that combine larger populations with higher "
        "vulnerability, while still obeying the policy rules you set. Coverage accounting is kept separate from "
        "the objective so that reporting assumptions do not get mixed into the welfare calculation."
    )
    st.markdown("#### 1. Objective: favor places that are both populous and vulnerable")
    st.latex(
        r"""
        \max \sum_{i \in I}\sum_{k \in K}\sum_{t \in T}
        \omega_t \, b_k \, v_i \, p_i \, x_{i,k,t}
        """
    )
    _note(
        "This is the score the model tries to maximize. A cell receives more priority when it has more people "
        "(`p_i`), higher vulnerability (`v_i`), a more attractive aid type (`b_k`), and, if you choose it, more "
        "weight for earlier action (`ω_t`). In plain language: the model prefers sending stronger forms of aid to "
        "more exposed places with more people at stake."
    )
    st.markdown("#### 2. Budget rule: each phase must stay inside the money available")
    st.latex(
        r"""
        \sum_{i \in I}\sum_{k \in K} c_k x_{i,k,t}
        \le B_t \quad \text{or} \quad
        \sum_{i \in I}\sum_{k \in K} c_k x_{i,k,t} = B_t
        \qquad \forall t \in T
        """
    )
    _note(
        "This line says spending in phase `t` cannot exceed the budget for that phase. You can let the model "
        "underspend (`≤`) or force exact spending (`=`). Keeping both options visible makes the budget "
        "assumption explicit and consistent with the mathematical formulation."
    )
    st.markdown("#### 3. Coverage cap: do not claim more effective coverage than the people present")
    st.latex(
        r"""
        \sum_{k \in K}\sum_{t \in T} q_k x_{i,k,t}
        \le \bar{c}\, p_i
        \qquad \forall i \in I
        """
    )
    _note(
        "Here `q_k` converts one unit of an item into people-equivalent coverage for reporting. The cap prevents "
        "the model from claiming that a cell has covered more people than actually live there. This matters "
        "because `q_k` is a reporting assumption, not the welfare weight used in the objective."
    )
    st.markdown("#### 4. Fairness rule: compare cost-weighted support across groups")
    st.latex(
        r"""
        s_{g,t} = \sum_{i \in g}\sum_{k \in K} c_k x_{i,k,t},
        \qquad
        \left|
        \frac{s_{g,t}}{d_g} - \frac{s_{h,t}}{d_h}
        \right| \le \varepsilon
        \qquad \forall g,h,t
        """
    )
    _note(
        "The first part defines group support `s_{g,t}` as cost-weighted spending, not raw units. The second part "
        "compares normalized support across groups using `d_g`, which can represent population, need, or another "
        "chosen denominator. This avoids comparing raw quantities across unequal groups, which can create "
        "per-capita inequity."
    )
    st.markdown("#### 5. High-vulnerability floor: reserve a minimum budget share for the most exposed cells")
    st.latex(
        r"""
        \sum_{i \in H}\sum_{k \in K} c_k x_{i,k,t}
        \ge \gamma B_t
        \qquad \forall t \in T
        """
    )
    _note(
        "This rule says that at least a share `γ` of each phase budget must be spent inside the high-vulnerability "
        "set `H`. The key point is dimensional consistency: both sides are in money terms. That is why the left-hand "
        "side uses `c_k x_{i,k,t}` rather than raw allocations."
    )
    st.markdown("#### 6. How to read the symbols")
    st.markdown(
        """
        - `i`: a grid cell on the Purba Medinipur map
        - `k`: an aid type such as cash, seedlings, or protective kits
        - `t`: a phase or time step
        - `x_{i,k,t}`: how much of aid type `k` is sent to cell `i` in phase `t`
        - `c_k`: unit cost of aid type `k`
        - `b_k`: benefit weight for aid type `k` inside the objective
        - `q_k`: coverage-per-unit mapping used for reporting coverage metrics
        - `v_i`: vulnerability score in cell `i`
        - `p_i`: population in cell `i`
        - `B_t`: total budget in phase `t`
        - `ε`: fairness tolerance
        - `γ`: minimum budget share reserved for high-vulnerability cells
        """
    )
    _callout(
        "A simple way to interpret the full model is this: the objective decides where aid is most valuable, the "
        "constraints define what is feasible and fair, and the reporting metrics describe what the final plan "
        "achieves. Those three roles are now kept deliberately separate."
    )


def _render_policy_guide() -> None:
    with st.expander("What the main controls mean", expanded=False):
        st.markdown(
            """
            #### Planning horizon and budget

            - `Time steps`: The number of decision rounds. If you choose `3`, the app plans phase 1, phase 2, and phase 3 separately.
            - `Budgets`: The money available in each round, entered in the same order as the time steps.
            - `Budget mode`: `At most` allows the optimizer to leave money unspent if spending it would add little value. `Use entire budget` forces the model to spend every last unit.
            - `Early delivery bonus`: Extra weight for acting sooner. A higher value nudges the model toward earlier delivery when two options otherwise look similar.

            #### Fairness and group protection

            - `Group construction`: How the map is partitioned when fairness is checked. Think of it as the rule that says which cells belong to the same comparison group.
            - `Equity mode`: The fairness yardstick. `raw_spend` compares money totals, `per_capita_spend` compares money per person, and `need_weighted_spend` compares money relative to modeled need.
            - `Equity tolerance ε`: How far groups are allowed to differ under the chosen fairness rule. Smaller values mean a stricter fairness requirement.
            - `High-vulnerability threshold`: The cutoff used to define the most exposed cells on the map.
            - `Protected HV budget share γ`: The minimum share of each phase budget that must go to those highest-risk cells.

            #### Aid assumptions

            - `Benefit weight`: How attractive an aid item is in the optimization objective. It tells the model how valuable one more unit of that item is, relative to the others.
            - `Coverage per unit`: How much people-equivalent coverage one unit of that item represents in the reporting metrics.
            - `Capacity`: A stock limit. If you set a capacity, the model cannot allocate more of that item than is available in total.
            - `Early only`: Restricts a given aid item to the first phase only. This is useful for items that only make sense before the hazard arrives.
            """
        )


def _build_hazard_controls() -> tuple[list[HazardConfig], str]:
    _section_intro(
        "Hazard design",
        "Choose the hazard patterns you want to overlay on the district. The sliders keep the shapes inside sensible ranges so it is easy to build a plausible scenario without hand-editing a table.",
    )

    selected_shapes = st.multiselect(
        "Hazard families",
        options=list(SUPPORTED_SHAPES),
        default=["circular", "wavy_line"],
        format_func=lambda name: HAZARD_LABELS.get(name, name.replace("_", " ").title()),
        help="Pick one or more shapes. Each selected shape becomes one component of the synthetic vulnerability field.",
    )

    if not selected_shapes:
        st.warning("Select at least one hazard family to build the vulnerability map.")
        return [], _signature_payload([])

    hazard_configs: list[HazardConfig] = []
    rendered = st.columns(2)
    for idx, shape in enumerate(selected_shapes):
        defaults = HAZARD_DEFAULTS[shape]
        with rendered[idx % 2]:
            with st.container(border=True):
                st.markdown(f"#### {HAZARD_LABELS[shape]}")
                _note(HAZARD_DESCRIPTIONS[shape])
                col1, col2 = st.columns(2)
                with col1:
                    n_centers = st.slider(
                        "Number of centers",
                        min_value=1,
                        max_value=6,
                        value=int(defaults.n_centers),
                        step=1,
                        key=f"hazard_{shape}_centers",
                        help="More centers spread the hazard across more places.",
                    )
                with col2:
                    spread = st.slider(
                        "Spread",
                        min_value=0.03,
                        max_value=0.25,
                        value=float(defaults.spread),
                        step=0.01,
                        key=f"hazard_{shape}_spread",
                        help="Higher values create broader affected areas. Lower values create tighter hotspots.",
                    )

                if shape == "elliptical":
                    ellipse_ratio = st.slider(
                        "Ellipse ratio",
                        min_value=1.0,
                        max_value=4.0,
                        value=float(defaults.ellipse_ratio),
                        step=0.1,
                        key=f"hazard_{shape}_ratio",
                        help="Higher values stretch the hotspot into a longer oval.",
                    )
                else:
                    ellipse_ratio = float(defaults.ellipse_ratio)
                    _note("Ellipse ratio is only used for elliptical hazards.")

                hazard_configs.append(
                    HazardConfig(
                        shape=shape,
                        n_centers=int(n_centers),
                        spread=float(spread),
                        ellipse_ratio=float(ellipse_ratio),
                    )
                )

    signature = _signature_payload([asdict(cfg) for cfg in hazard_configs])
    return hazard_configs, signature


def _build_aid_controls() -> tuple[dict[str, AidTypeConfig], str]:
    defaults = default_aid_types()

    _section_intro(
        "Aid assumptions",
        "These settings define what each aid item costs, how strongly the model values it, how much coverage one unit is assumed to provide, and whether there are stock or timing limits.",
    )
    _callout(
        "Read the three key columns this way: `cost` is how much one unit costs, `benefit weight` tells the optimization how attractive the item is, and `coverage per unit` is used only for reporting how much effective coverage the plan delivers."
    )

    aid_tabs = st.tabs([AID_TITLES["cash"], AID_TITLES["seedlings"], AID_TITLES["protective"]])
    aid_types: dict[str, AidTypeConfig] = {}

    for aid_name, tab in zip(["cash", "seedlings", "protective"], aid_tabs):
        cfg = defaults[aid_name]
        with tab:
            _note(AID_DESCRIPTIONS[aid_name])

            top = st.columns(3)
            with top[0]:
                enabled = st.checkbox(
                    "Include this item",
                    value=cfg.enabled,
                    key=f"{aid_name}_enabled",
                    help="Turn the item on or off in the allocation model.",
                )
            with top[1]:
                early_only = st.checkbox(
                    "Phase 1 only",
                    value=cfg.early_only,
                    key=f"{aid_name}_early_only",
                    help="If checked, this item can only be allocated in the first time step.",
                )
            with top[2]:
                if cfg.is_integer:
                    st.checkbox(
                        "Whole units only",
                        value=True,
                        key=f"{aid_name}_integer",
                        disabled=True,
                        help="This item is modeled in whole units.",
                    )
                else:
                    st.checkbox(
                        "Whole units only",
                        value=False,
                        key=f"{aid_name}_integer",
                        disabled=True,
                        help="Cash can be allocated fractionally in the model.",
                    )

            mid = st.columns(3)
            with mid[0]:
                cost = st.number_input(
                    "Cost per unit",
                    min_value=0.0,
                    value=float(cfg.cost),
                    step=0.1,
                    key=f"{aid_name}_cost",
                    help="The budget cost of one unit of this item.",
                )
            with mid[1]:
                benefit_weight = st.slider(
                    "Benefit weight",
                    min_value=0.0,
                    max_value=3.0,
                    value=float(cfg.benefit_weight),
                    step=0.05,
                    key=f"{aid_name}_benefit",
                    help="Higher values make the optimizer prefer this item more strongly, all else equal.",
                )
            with mid[2]:
                coverage_per_unit = st.slider(
                    "Coverage per unit",
                    min_value=0.0,
                    max_value=3.0,
                    value=float(cfg.coverage_per_unit),
                    step=0.05,
                    key=f"{aid_name}_coverage",
                    help="This controls the reported coverage metric, not the direct budget cost.",
                )

            lower = st.columns(2)
            with lower[0]:
                max_alloc = st.number_input(
                    "Maximum units per cell per phase",
                    min_value=0.0,
                    value=float(cfg.max_alloc),
                    step=50.0 if aid_name != "cash" else 100.0,
                    key=f"{aid_name}_max",
                    help="A local cap that stops the model from concentrating too much of one item in one cell and phase.",
                )
            with lower[1]:
                if aid_name == "cash":
                    capacity = None
                    _note("Cash is left unconstrained at the district level in the default setup.")
                else:
                    use_capacity = st.checkbox(
                        "Apply district-wide stock cap",
                        value=cfg.capacity is not None,
                        key=f"{aid_name}_use_capacity",
                        help="Use this if there is a hard stock limit for the item across the whole district.",
                    )
                    if use_capacity:
                        capacity = st.number_input(
                            "Total units available",
                            min_value=0.0,
                            value=float(cfg.capacity or 0.0),
                            step=50.0,
                            key=f"{aid_name}_capacity",
                            help="The total stock available for this item across all time steps and cells.",
                        )
                    else:
                        capacity = None

            aid_types[aid_name] = AidTypeConfig(
                cost=float(cost),
                benefit_weight=float(benefit_weight),
                coverage_per_unit=float(coverage_per_unit),
                min_alloc=0.0,
                max_alloc=float(max_alloc),
                capacity=capacity,
                enabled=bool(enabled),
                is_integer=bool(cfg.is_integer),
                early_only=bool(early_only),
            )

    signature = _signature_payload({name: asdict(cfg) for name, cfg in aid_types.items()})
    return aid_types, signature


def _compute_signature(
    *,
    time_steps: int,
    budget_input: str,
    budget_mode_label: str,
    solver_label: str,
    group_label: str,
    num_groups: int,
    combine_method: str,
    master_seed: int,
    equity_label: str,
    equity_tolerance: float,
    high_vulnerability_threshold_pct: int,
    gamma: float,
    early_bonus: float,
    drop_zero_population: bool,
    run_stress_test: bool,
    scenario_count: int,
    perturbation: float,
    run_runtime_benchmark: bool,
    hazard_signature: str,
    aid_signature: str,
) -> str:
    payload = [
        str(time_steps),
        budget_input,
        budget_mode_label,
        solver_label,
        group_label,
        str(num_groups),
        combine_method,
        str(master_seed),
        equity_label,
        str(equity_tolerance),
        str(high_vulnerability_threshold_pct),
        str(gamma),
        str(early_bonus),
        str(drop_zero_population),
        str(run_stress_test),
        str(scenario_count),
        str(perturbation),
        str(run_runtime_benchmark),
        hazard_signature,
        aid_signature,
    ]
    return md5("||".join(payload).encode("utf-8")).hexdigest()


def _format_policy_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["BudgetUtilization"] = 100.0 * out["BudgetUtilization"]
    out["CoverageRate"] = 100.0 * out["CoverageRate"]
    out["HighVulnerabilityCoverageRate"] = 100.0 * out["HighVulnerabilityCoverageRate"]
    out["HighVulnerabilitySpendShare"] = 100.0 * out["HighVulnerabilitySpendShare"]
    out = out.rename(
        columns={
            "ObjectiveValue": "Objective value",
            "TotalSpend": "Total spend",
            "BudgetUtilization": "Budget used (%)",
            "CoverageRate": "Coverage (%)",
            "HighVulnerabilityCoverageRate": "HV coverage (%)",
            "TargetingCorrelation": "Targeting correlation",
            "HighVulnerabilitySpendShare": "HV spend share (%)",
            "MaxEquityGap": "Max equity gap",
        }
    )
    if "Objective value" in out.columns:
        out["Objective value"] = out["Objective value"].where(out["Objective value"].notna(), "NA")
    return out.round(3)


def _format_budget_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["BudgetUtilization"] = 100.0 * out["BudgetUtilization"]
    out["CoverageRate"] = 100.0 * out["CoverageRate"]
    out["HighVulnerabilityCoverageRate"] = 100.0 * out["HighVulnerabilityCoverageRate"]
    out["HighVulnerabilitySpendShare"] = 100.0 * out["HighVulnerabilitySpendShare"]
    out = out.rename(
        columns={
            "BudgetMode": "Budget mode",
            "ObjectiveValue": "Objective value",
            "TotalSpend": "Total spend",
            "BudgetUtilization": "Budget used (%)",
            "CoverageRate": "Coverage (%)",
            "HighVulnerabilityCoverageRate": "HV coverage (%)",
            "TargetingCorrelation": "Targeting correlation",
            "HighVulnerabilitySpendShare": "HV spend share (%)",
        }
    )
    if "Objective value" in out.columns:
        out["Objective value"] = out["Objective value"].where(out["Objective value"].notna(), "NA")
    return out.round(3)


def _format_time_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["BudgetUtilization"] = 100.0 * out["BudgetUtilization"]
    out["HighVulnerabilitySpendShare"] = 100.0 * out["HighVulnerabilitySpendShare"]
    return out.rename(
        columns={
            "Time_Step": "Time step",
            "TotalUnits": "Total units",
            "TotalSpend": "Total spend",
            "CoverageEquivalent": "Coverage equivalent",
            "Budget": "Budget",
            "BudgetUtilization": "Budget used (%)",
            "HighVulnerabilitySpend": "HV spend",
            "HighVulnerabilitySpendShare": "HV spend share (%)",
        }
    ).round(3)


def _format_fairness_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.rename(
        columns={
            "Time_Step": "Time step",
            "MinEquityMetric": "Minimum fairness value",
            "MaxEquityMetric": "Maximum fairness value",
            "EquityGap": "Fairness gap",
            "EquityMode": "Fairness rule",
        }
    ).round(4)


def _format_scenario_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["HighVulnerabilityCoverageRate"] = 100.0 * out["HighVulnerabilityCoverageRate"]
    out["CoverageRate"] = 100.0 * out["CoverageRate"]
    out["BudgetUtilization"] = 100.0 * out["BudgetUtilization"]
    out["HighVulnerabilitySpendShare"] = 100.0 * out["HighVulnerabilitySpendShare"]
    out = out.rename(
        columns={
            "Scenario": "Scenario",
            "Status": "Status",
            "ObjectiveValue": "Objective value",
            "HighVulnerabilityCoverageRate": "HV coverage (%)",
            "TargetingCorrelation": "Targeting correlation",
            "CoverageRate": "Coverage (%)",
            "BudgetUtilization": "Budget used (%)",
            "HighVulnerabilitySpendShare": "HV spend share (%)",
            "RuntimeSeconds": "Runtime (s)",
        }
    )
    if "Objective value" in out.columns:
        out["Objective value"] = out["Objective value"].where(out["Objective value"].notna(), "NA")
    return out.round(3)


def _stress_takeaway(summary_df: pd.DataFrame) -> str:
    valid = summary_df.dropna(subset=["ObjectiveValue"])
    if valid.empty:
        return "No valid stress-test runs are available to interpret."

    mean_obj = float(valid["ObjectiveValue"].mean())
    spread = float(valid["ObjectiveValue"].max() - valid["ObjectiveValue"].min())
    spread_ratio = spread / max(abs(mean_obj), 1e-9)

    if spread_ratio < 0.02:
        return "The stress test is tight. The objective changes very little across perturbed scenarios, which suggests the plan is stable to modest forecast uncertainty."
    if spread_ratio < 0.08:
        return "The stress test shows some movement, but the plan remains broadly stable. The ranking of priorities is unlikely to change dramatically under small forecast errors."
    return "The stress test is wide. Small changes in the vulnerability surface are producing materially different outcomes, so the plan should be read as sensitive to forecast uncertainty."


def _runtime_takeaway(runtime_df: pd.DataFrame) -> str:
    if runtime_df.empty:
        return "No runtime runs are available."

    statuses = runtime_df["Status"].astype(str).str.lower()
    optimal_share = float(statuses.eq("optimal").mean())
    if optimal_share >= 0.999:
        return "These runs solved cleanly. The line shows how end-to-end solve time rises as the sampled problem gets larger."
    if optimal_share > 0.0:
        return "Some benchmark runs solved cleanly and some did not. That usually means the policy settings are becoming harder to solve as the sampled problem grows."
    return "The benchmark ran, but no sampled instance returned an optimal solution under the current settings."


def _comparison_takeaway(policy_df: pd.DataFrame) -> str:
    if policy_df.empty:
        return "No comparison is available."

    indexed = policy_df.set_index("Policy")
    if not {"Optimized", "Blanket"}.issubset(indexed.index):
        return "Both policies are not available in the current comparison table."

    optimized = indexed.loc["Optimized"]
    blanket = indexed.loc["Blanket"]
    hv_cov_diff = 100.0 * (
        float(optimized["HighVulnerabilityCoverageRate"]) - float(blanket["HighVulnerabilityCoverageRate"])
    )
    hv_spend_diff = 100.0 * (
        float(optimized["HighVulnerabilitySpendShare"]) - float(blanket["HighVulnerabilitySpendShare"])
    )

    return (
        f"In this run, the optimized plan changes high-vulnerability coverage by {hv_cov_diff:+.1f} percentage points "
        f"and changes the high-vulnerability spend share by {hv_spend_diff:+.1f} percentage points relative to the blanket baseline."
    )


def _budget_sensitivity_takeaway(df: pd.DataFrame) -> str:
    if df.empty or len(df) < 2:
        return "No budget sensitivity comparison is available."

    numeric = df.copy()
    for column in ["ObjectiveValue", "TotalSpend", "CoverageRate", "HighVulnerabilityCoverageRate"]:
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")

    if (
        numeric["ObjectiveValue"].nunique(dropna=True) <= 1
        and numeric["TotalSpend"].nunique(dropna=True) <= 1
        and numeric["CoverageRate"].nunique(dropna=True) <= 1
        and numeric["HighVulnerabilityCoverageRate"].nunique(dropna=True) <= 1
    ):
        return "Under the current settings, allowing underspending versus forcing exact spending does not materially change the result. The model already wants to use the full budget."

    return "Under the current settings, the result does change when exact spending is enforced. The sensitivity view makes this budget-policy choice explicit."


def _run_pipeline(
    *,
    budgets: list[float],
    hazard_configs: list[HazardConfig],
    aid_types: dict[str, AidTypeConfig],
    budget_mode_label: str,
    solver_label: str,
    equity_label: str,
    equity_tolerance: float,
    high_vulnerability_threshold_pct: int,
    gamma: float,
    early_bonus: float,
    combine_method: str,
    master_seed: int,
    group_label: str,
    num_groups: int,
    drop_zero_population: bool,
    run_stress_test: bool,
    scenario_count: int,
    perturbation: float,
    run_runtime_benchmark: bool,
) -> dict[str, object]:
    budget_mode = "exact" if budget_mode_label.startswith("Use entire") else "at_most"
    config = ModelConfig(
        budgets=budgets,
        solver_name=SOLVER_OPTIONS[solver_label],
        budget_mode=budget_mode,
        equity_mode=EQUITY_OPTIONS[equity_label],
        equity_tolerance=float(equity_tolerance),
        high_vulnerability_threshold=float(high_vulnerability_threshold_pct) / 100.0,
        high_vulnerability_budget_share=float(gamma),
        early_bonus=float(early_bonus),
        group_column="Group",
        coverage_cap_ratio=1.0,
    )

    df_sim = simulate_vulnerability(
        base_dir=str(BASE_DIR),
        hazard_configs=hazard_configs,
        combine_method=combine_method,
        master_seed=int(master_seed),
        group_method=GROUP_OPTIONS[group_label],
        num_groups=int(num_groups),
        drop_zero_population=drop_zero_population,
    )

    opt_result = run_optimization(df=df_sim, aid_types=aid_types, config=config)
    blanket_result = run_blanket_allocation(df=df_sim, aid_types=aid_types, config=config)
    policy_comparison = compare_optimized_vs_blanket(
        optimized_result=opt_result,
        blanket_result=blanket_result,
    )
    budget_sensitivity = run_budget_sensitivity(df=df_sim, aid_types=aid_types, base_config=config)

    if run_stress_test:
        scenario_results = run_scenario_stress_test(
            df=df_sim,
            aid_types=aid_types,
            config=config,
            n_scenarios=int(scenario_count),
            perturb_magnitude=float(perturbation),
            random_seed=int(master_seed) + 99,
        )
    else:
        scenario_results = None

    if run_runtime_benchmark:
        runtime_results = benchmark_runtime(
            df=df_sim,
            aid_types=aid_types,
            config=replace(config, stream_solver=False),
            sample_sizes=(500, 1_000, 2_000, 4_000),
            repeats=1,
            random_seed=int(master_seed) + 199,
            scale_budgets_to_sample=True,
        )
    else:
        runtime_results = None

    return {
        "config": config,
        "aid_types": aid_types,
        "df_sim": df_sim,
        "opt_result": opt_result,
        "blanket_result": blanket_result,
        "policy_comparison": policy_comparison,
        "budget_sensitivity": budget_sensitivity,
        "scenario_results": scenario_results,
        "runtime_results": runtime_results,
    }


def _render_results(results: dict[str, object]) -> None:
    df_sim = results["df_sim"]
    opt_result = results["opt_result"]
    blanket_result = results["blanket_result"]
    policy_comparison = results["policy_comparison"]
    budget_sensitivity = results["budget_sensitivity"]
    scenario_results = results["scenario_results"]
    runtime_results = results["runtime_results"]
    summary = opt_result["summary"]

    st.markdown("## Results")

    with st.container(border=True):
        _section_intro(
            "Headline results",
            "These top-line figures summarize what the optimized plan achieved under the current assumptions.",
        )
        row1 = st.columns(4)
        with row1[0]:
            _metric_card("Status", str(summary["status"]))
        with row1[1]:
            _metric_card(
                "Objective value",
                f"{summary['objective_value']:.2f}" if summary["objective_value"] is not None else "NA",
                "The model's internal score. Higher is better within this formulation.",
            )
        with row1[2]:
            _metric_card("Budget used", f"{100.0 * summary['budget_utilization']:.1f}%")
        with row1[3]:
            _metric_card("Runtime", f"{summary['total_runtime_seconds']:.2f}s")

        row2 = st.columns(4)
        with row2[0]:
            _metric_card("Overall coverage", f"{100.0 * summary['coverage_rate']:.1f}%")
        with row2[1]:
            _metric_card("HV coverage", f"{100.0 * summary['high_vulnerability_coverage_rate']:.1f}%")
        with row2[2]:
            _metric_card("HV spend share", f"{100.0 * summary['high_vulnerability_spend_share']:.1f}%")
        with row2[3]:
            _metric_card("Cells analyzed", f"{summary['n_cells']:,}")

    result_tabs = st.tabs(["Overview", "Maps", "Stress test", "Runtime", "Data"])

    with result_tabs[0]:
        with st.container(border=True):
            _section_intro(
                "1. The landscape before any aid is allocated",
                "These charts describe the district the optimizer is looking at. The histograms show how population and vulnerability are distributed across cells. The map shows where the synthetic hazard surface is concentrated.",
            )
            hist_col1, hist_col2 = st.columns(2)
            with hist_col1:
                st.altair_chart(
                    build_histogram(
                        df_sim.assign(VulnerabilityPct=100.0 * df_sim["Vulnerability"]),
                        column="Population",
                        color="#3E6A8D",
                        bins=30,
                        title="Population distribution",
                    ),
                    use_container_width=True,
                )
            with hist_col2:
                st.altair_chart(
                    build_histogram(
                        df_sim.assign(VulnerabilityPct=100.0 * df_sim["Vulnerability"]),
                        column="VulnerabilityPct",
                        color="#D77A3D",
                        bins=30,
                        title="Vulnerability distribution (%)",
                    ),
                    use_container_width=True,
                )
            st.altair_chart(build_vulnerability_map(df_sim), use_container_width=True)

        with st.container(border=True):
            _section_intro(
                "2. How the optimized plan uses time and budget",
                "This section shows how the optimized policy spreads support across phases. The chart shows the delivery pattern over time. The table gives the same information in numeric form.",
            )
            st.altair_chart(
                build_time_step_allocation_chart(opt_result["allocations"]),
                use_container_width=True,
            )
            st.dataframe(
                _format_time_table(opt_result["time_summary"]),
                hide_index=True,
                use_container_width=True,
            )

        with st.container(border=True):
            _section_intro(
                "3. Which aid types drive the result",
                "These three charts show how much of each aid type was used, how much money each one absorbed, and how much coverage-equivalent each one contributed.",
            )
            aid_charts = build_aid_type_summary_charts(opt_result["allocations"])
            aid_col1, aid_col2, aid_col3 = st.columns(3)
            with aid_col1:
                st.altair_chart(aid_charts["units_chart"], use_container_width=True)
            with aid_col2:
                st.altair_chart(aid_charts["spend_chart"], use_container_width=True)
            with aid_col3:
                st.altair_chart(aid_charts["coverage_chart"], use_container_width=True)

        with st.container(border=True):
            _section_intro(
                "4. Optimized plan versus blanket baseline",
                "The comparison below asks a simple question: what changes when aid is targeted by the model instead of being spread in proportion to population alone?",
            )
            _callout(
                "Focus on the two client-facing signals here. Higher high-vulnerability coverage is better. Higher high-vulnerability spend share means more of the budget is reaching the most exposed cells."
            )
            _note(_comparison_takeaway(policy_comparison))
            _note(
                "The table below also reports a technical targeting correlation. That number can move differently from the two charts because the optimization objective still values population size and fairness, not vulnerability alone."
            )
            compare_col1, compare_col2 = st.columns(2)
            with compare_col1:
                st.altair_chart(
                    build_policy_metric_chart(
                        policy_comparison,
                        "HighVulnerabilityCoverageRate",
                        title="Coverage in high-vulnerability cells",
                        y_title="HV coverage (%)",
                        percent=True,
                    ),
                    use_container_width=True,
                )
            with compare_col2:
                st.altair_chart(
                    build_policy_metric_chart(
                        policy_comparison,
                        "HighVulnerabilitySpendShare",
                        title="Budget share reaching high-vulnerability cells",
                        y_title="HV spend share (%)",
                        percent=True,
                    ),
                    use_container_width=True,
                )
            st.dataframe(
                _format_policy_table(policy_comparison),
                hide_index=True,
                use_container_width=True,
            )

        if not opt_result["group_summary"].empty:
            with st.container(border=True):
                _section_intro(
                    "5. Fairness across groups",
                    "The bars show how much money reached each group in each phase. The fairness table reports the spread in the chosen fairness metric. Smaller gaps mean a more even allocation under the selected rule.",
                )
                st.altair_chart(
                    build_group_allocation_chart(opt_result["group_summary"]),
                    use_container_width=True,
                )
                st.dataframe(
                    _format_fairness_table(opt_result["fairness_summary"]),
                    hide_index=True,
                    use_container_width=True,
                )

        with st.expander("Method check: sensitivity to the budget rule", expanded=False):
            _note(
                "This comparison checks whether exact spending changes the result relative to allowing underspending."
            )
            _callout(_budget_sensitivity_takeaway(budget_sensitivity))
            st.altair_chart(build_budget_sensitivity_chart(budget_sensitivity), use_container_width=True)
            st.dataframe(
                _format_budget_table(budget_sensitivity),
                hide_index=True,
                use_container_width=True,
            )

    with result_tabs[1]:
        with st.container(border=True):
            _section_intro(
                "Map view",
                "Use these controls to compare the optimized plan with the blanket baseline for the same phase and aid type. Darker cells received more units.",
            )
            controls = st.columns(2)
            available_times = sorted(opt_result["time_summary"]["Time_Step"].astype(int).tolist())
            available_aid = (
                ["All"] + sorted(opt_result["allocations"]["AidType"].unique().tolist())
                if not opt_result["allocations"].empty
                else ["All"]
            )
            with controls[0]:
                picked_time = st.selectbox("Time step", options=available_times, key="result_map_time")
            with controls[1]:
                picked_aid = st.selectbox("Aid type", options=available_aid, key="result_map_aid")

            opt_map = prepare_allocation_map_data(
                base_df=df_sim,
                allocations=opt_result["allocations"],
                time_step=int(picked_time),
                aid_type=picked_aid,
            )
            blanket_map = prepare_allocation_map_data(
                base_df=df_sim,
                allocations=blanket_result["allocations"],
                time_step=int(picked_time),
                aid_type=picked_aid,
            )

            map_col1, map_col2 = st.columns(2)
            with map_col1:
                st.altair_chart(
                    build_allocation_map(opt_map, title=f"Optimized allocation map — t={picked_time}"),
                    use_container_width=True,
                )
            with map_col2:
                st.altair_chart(
                    build_allocation_map(blanket_map, title=f"Blanket allocation map — t={picked_time}"),
                    use_container_width=True,
                )

        with st.container(border=True):
            _section_intro(
                "Base vulnerability map",
                "This is the underlying vulnerability surface that the allocation model is reacting to. It stays fixed while you switch between allocation views above.",
            )
            st.altair_chart(build_vulnerability_map(df_sim), use_container_width=True)

    with result_tabs[2]:
        if scenario_results is None:
            st.caption("Stress testing was not enabled for this run.")
        else:
            scenario_summary = scenario_results["scenario_summary"]
            with st.container(border=True):
                _section_intro(
                    "How to read the stress test",
                    "Each scenario perturbs the vulnerability surface and re-solves the model. If the bars and summary values stay close together, the policy is robust. If they move sharply, the policy is sensitive to forecast uncertainty.",
                )
                _callout(_stress_takeaway(scenario_summary))
                valid_obj = scenario_summary["ObjectiveValue"].dropna()
                valid_cov = scenario_summary["CoverageRate"].dropna()
                metrics = st.columns(4)
                with metrics[0]:
                    _metric_card("Scenarios", f"{len(scenario_summary)}")
                with metrics[1]:
                    _metric_card(
                        "Average objective",
                        f"{valid_obj.mean():,.0f}" if not valid_obj.empty else "NA",
                    )
                with metrics[2]:
                    _metric_card(
                        "Objective range",
                        f"{(valid_obj.max() - valid_obj.min()):,.0f}" if not valid_obj.empty else "NA",
                    )
                with metrics[3]:
                    _metric_card(
                        "Average coverage",
                        f"{100.0 * valid_cov.mean():.1f}%" if not valid_cov.empty else "NA",
                    )

                st.altair_chart(build_scenario_chart(scenario_summary), use_container_width=True)
                st.dataframe(
                    _format_scenario_table(scenario_summary),
                    hide_index=True,
                    use_container_width=True,
                )

    with result_tabs[3]:
        if runtime_results is None:
            st.caption("Runtime benchmarking was not enabled for this run.")
        else:
            with st.container(border=True):
                _section_intro(
                    "How to read the runtime benchmark",
                    "This is a computation check, not a policy scorecard. The app solves smaller samples of the district and scales the budgets to the sample size so the benchmark stays comparable as the problem grows.",
                )
                _callout(_runtime_takeaway(runtime_results))
                st.altair_chart(build_runtime_chart(runtime_results), use_container_width=True)
                st.dataframe(runtime_results, hide_index=True, use_container_width=True)

    with result_tabs[4]:
        with st.container(border=True):
            _section_intro(
                "Downloadable outputs",
                "Use this tab when you want the raw allocation table or the detailed reporting tables behind the charts.",
            )
            st.download_button(
                label="Download optimized allocations (CSV)",
                data=opt_result["allocations"].to_csv(index=False).encode("utf-8"),
                file_name="optimized_allocations.csv",
                mime="text/csv",
            )
            st.dataframe(opt_result["allocations"], hide_index=True, use_container_width=True)
            st.dataframe(_format_policy_table(policy_comparison), hide_index=True, use_container_width=True)
            st.dataframe(_format_budget_table(budget_sensitivity), hide_index=True, use_container_width=True)
            if not opt_result["fairness_summary"].empty:
                st.dataframe(
                    _format_fairness_table(opt_result["fairness_summary"]),
                    hide_index=True,
                    use_container_width=True,
                )


def main() -> None:
    """
    Render the Streamlit dashboard.
    """

    st.set_page_config(
        page_title="Aid Allocation Optimizer",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)

    _render_intro()

    intro_tabs = st.tabs(["Plain English", "Model math"])
    with intro_tabs[0]:
        _render_plain_english()
    with intro_tabs[1]:
        _render_model_math()

    _render_policy_guide()
    st.divider()

    st.markdown("## Configure the simulation and policy")
    _note("The defaults give you a balanced starting point. Most users only need to adjust the budget, fairness choice, hazard shapes, and aid assumptions.")

    with st.container(border=True):
        _section_intro(
            "Planning horizon and budget",
            "Start here. These settings tell the app how many rounds of aid you want to plan, how much money is available in each round, and whether the optimizer may leave money unspent.",
        )
        row = st.columns(3)
        with row[0]:
            time_steps = st.number_input(
                "Time steps",
                min_value=1,
                max_value=8,
                value=3,
                step=1,
                help="The number of decision rounds in the planning horizon.",
            )
        with row[1]:
            budget_input = st.text_input(
                "Budgets",
                value="1000000, 500000, 300000",
                help="One budget per time step, separated by commas.",
            )
        with row[2]:
            budget_mode_label = st.selectbox(
                "Budget mode",
                options=["At most budget (<=)", "Use entire budget (=)"],
                index=0,
                help="Choose whether the model may leave some budget unused or must spend each round exactly.",
            )

    with st.container(border=True):
        _section_intro(
            "Fairness and protection rules",
            "These settings tell the model how evenly it should spread spending across groups and how strongly it should protect the highest-vulnerability cells.",
        )
        row1 = st.columns(3)
        with row1[0]:
            group_label = st.selectbox(
                "Group construction",
                options=list(GROUP_OPTIONS),
                index=0,
                help="This controls how the district is partitioned for fairness reporting and fairness constraints.",
            )
        with row1[1]:
            num_groups = st.number_input(
                "Number of groups",
                min_value=1,
                max_value=12,
                value=4,
                step=1,
                help="How many group partitions the fairness rule should use.",
            )
        with row1[2]:
            equity_label = st.selectbox(
                "Fairness rule",
                options=list(EQUITY_OPTIONS),
                index=0,
                help="Per-capita spend is the most intuitive default if groups vary in population size.",
            )

        row2 = st.columns(3)
        with row2[0]:
            equity_tolerance = st.number_input(
                "Equity tolerance ε",
                min_value=0.0,
                value=5.0,
                step=1.0,
                help="Smaller values enforce tighter fairness across groups.",
            )
        with row2[1]:
            high_vulnerability_threshold_pct = st.slider(
                "High-vulnerability threshold (%)",
                min_value=0,
                max_value=100,
                value=70,
                step=1,
                help="Cells at or above this vulnerability level are treated as high-vulnerability locations.",
            )
        with row2[2]:
            gamma = st.slider(
                "Protected HV budget share γ",
                min_value=0.0,
                max_value=1.0,
                value=0.20,
                step=0.05,
                help="The minimum share of each round's budget that must go to high-vulnerability cells.",
            )

        row3 = st.columns(2)
        with row3[0]:
            early_bonus = st.number_input(
                "Early delivery bonus",
                min_value=0.0,
                value=0.0,
                step=0.1,
                help="Higher values reward earlier action in the objective.",
            )
        with row3[1]:
            combine_method = st.selectbox(
                "Hazard combination rule",
                options=["max", "sum"],
                index=0,
                help="`max` takes the strongest hazard at each cell. `sum` layers hazards on top of one another.",
            )

    with st.container(border=True):
        _section_intro(
            "Technical and diagnostic options",
            "Most users can leave these at their defaults. They mainly affect reproducibility and the optional analysis tabs.",
        )
        row1 = st.columns(4)
        with row1[0]:
            solver_label = st.selectbox(
                "Optimization engine",
                options=list(SOLVER_OPTIONS),
                index=0,
                help="HiGHS is usually the best default choice.",
            )
        with row1[1]:
            master_seed = st.number_input(
                "Simulation seed",
                min_value=0,
                value=42,
                step=1,
                help="Change this to generate a different synthetic hazard realization with the same settings.",
            )
        with row1[2]:
            drop_zero_population = st.checkbox(
                "Drop zero-population cells",
                value=True,
                help="This reduces problem size by removing empty cells from the analysis.",
            )
        with row1[3]:
            run_runtime_benchmark = st.checkbox(
                "Run runtime benchmark",
                value=False,
                help="Adds a computation-speed check based on progressively larger samples of the district.",
            )

        row2 = st.columns(2)
        with row2[0]:
            run_stress_test = st.checkbox(
                "Run scenario stress test",
                value=False,
                help="Perturbs the vulnerability field and resolves the model to show how sensitive the plan is to uncertainty.",
            )
        with row2[1]:
            if run_stress_test:
                scenario_count = st.number_input(
                    "Stress-test scenarios",
                    min_value=2,
                    max_value=20,
                    value=6,
                    step=1,
                    help="How many perturbed scenarios to test.",
                )
                perturbation = st.number_input(
                    "Scenario perturbation magnitude",
                    min_value=0.01,
                    max_value=0.30,
                    value=0.08,
                    step=0.01,
                    help="Higher values make each stress-test scenario deviate more from the base vulnerability surface.",
                )
            else:
                scenario_count = 0
                perturbation = 0.08
                _note("Turn on the stress test if you want to see whether the result holds up under modest forecast error.")

    hazard_configs, hazard_signature = _build_hazard_controls()
    aid_types, aid_signature = _build_aid_controls()

    current_signature = _compute_signature(
        time_steps=int(time_steps),
        budget_input=budget_input,
        budget_mode_label=budget_mode_label,
        solver_label=solver_label,
        group_label=group_label,
        num_groups=int(num_groups),
        combine_method=combine_method,
        master_seed=int(master_seed),
        equity_label=equity_label,
        equity_tolerance=float(equity_tolerance),
        high_vulnerability_threshold_pct=int(high_vulnerability_threshold_pct),
        gamma=float(gamma),
        early_bonus=float(early_bonus),
        drop_zero_population=bool(drop_zero_population),
        run_stress_test=bool(run_stress_test),
        scenario_count=int(scenario_count),
        perturbation=float(perturbation),
        run_runtime_benchmark=bool(run_runtime_benchmark),
        hazard_signature=hazard_signature,
        aid_signature=aid_signature,
    )

    if st.button("Run simulation and optimization", type="primary", use_container_width=True):
        try:
            if not hazard_configs:
                raise ValueError("Select at least one hazard family before running the model.")

            budgets = _parse_budgets(budget_input, int(time_steps))
            with st.spinner("Running the full pipeline..."):
                st.session_state["run_outputs"] = _run_pipeline(
                    budgets=budgets,
                    hazard_configs=hazard_configs,
                    aid_types=aid_types,
                    budget_mode_label=budget_mode_label,
                    solver_label=solver_label,
                    equity_label=equity_label,
                    equity_tolerance=float(equity_tolerance),
                    high_vulnerability_threshold_pct=int(high_vulnerability_threshold_pct),
                    gamma=float(gamma),
                    early_bonus=float(early_bonus),
                    combine_method=combine_method,
                    master_seed=int(master_seed),
                    group_label=group_label,
                    num_groups=int(num_groups),
                    drop_zero_population=bool(drop_zero_population),
                    run_stress_test=bool(run_stress_test),
                    scenario_count=int(scenario_count),
                    perturbation=float(perturbation),
                    run_runtime_benchmark=bool(run_runtime_benchmark),
                )
            st.session_state["run_signature"] = current_signature
            st.session_state["run_error"] = None
        except Exception as exc:
            st.session_state["run_error"] = str(exc)

    if st.session_state.get("run_error"):
        st.error(f"Run failed: {st.session_state['run_error']}")

    results = st.session_state.get("run_outputs")
    if results is None:
        st.info("Run the model to populate the results dashboard.")
        return

    if st.session_state.get("run_signature") != current_signature:
        st.warning(
            "The inputs have changed since the last run. The results below still belong to the previous run until you click `Run simulation and optimization` again."
        )

    _render_results(results)


if __name__ == "__main__":
    main()
