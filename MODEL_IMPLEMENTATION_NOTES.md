# Model Implementation Notes

This note summarizes the main modeling choices in the current codebase and how
they map to the manuscript formulation.

## Equity

The allocation model enforces fairness on cost-weighted group spending rather
than raw aid quantities. By default, group spending is normalized by group
population, so the fairness metric compares per-capita support across groups:

- group spend: `s_{g,t} = sum_{i in g, k} cost_k x_{i,k,t}`
- fairness metric: `s_{g,t} / population_g`
- default rule: `|s_{g,t}/population_g - s_{h,t}/population_h| <= epsilon`

This avoids comparing heterogeneous item units directly and keeps the equity
constraint interpretable when groups have different population sizes.

## High-vulnerability budget floor

The high-vulnerability protection rule is written in budget units:

- `sum_{i in H, k} cost_k x_{i,k,t} >= gamma * B_t`

Here `gamma` is the protected budget share. The left- and right-hand sides are
therefore expressed in the same units.

## Budget mode

The model exposes budget use as an explicit policy choice:

- `at_most` corresponds to `<=`
- `exact` corresponds to `=`

The app and analysis helpers include a direct comparison between these two
modes, because exact spending and allowed underspending are not always
interchangeable once capacities, coverage caps, fairness rules, and protected
budget floors are active.

## Coverage and objective weights

The implementation separates objective weights from coverage accounting:

- `BenefitWeight` / `b_k`: objective-side effectiveness weight
- `CoveragePerUnit` / `q_k`: people-equivalent coverage mapping used in
  reporting and coverage caps

The objective keeps the population-and-vulnerability prioritization logic, while
coverage metrics use `q_k` only for reporting.

## Early-only aid

Items can optionally be restricted to the first phase through time-dependent
bounds. When `EarlyOnly=True`, the item's bounds are set to zero for `t > 1`.
This keeps the restriction compact and avoids a separate constraint family.

## Blanket baseline

The blanket baseline is intentionally simple: it allocates the baseline cash
item in proportion to population and does not use vulnerability information.
