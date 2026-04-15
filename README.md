# Aid Allocation Optimizer

This project rebuilds the anticipatory-aid allocation workflow for Purba Medinipur from scratch.
It keeps the real raster and district files, simplifies the Streamlit interface, and aligns the
code with the reviewer-sensitive modeling choices in the manuscript.

## What changed

- The app is now a single page.
- The simulation still uses the real Purba Medinipur population raster.
- Budget mode is explicit: `at_most` (`<=`) or `exact` (`=`).
- Equity is cost-weighted and defaults to per-capita spend rather than raw unweighted totals.
- The high-vulnerability rule uses a separate spend-share parameter `gamma`.
- Coverage uses `coverage_per_unit`, which is separate from the objective `benefit_weight`.
- Early-only aid is implemented through time-dependent bounds instead of a separate constraint block.

## Main files

- `app.py`: one-page Streamlit app
- `data_module.py`: raster + shapefile loading and group construction
- `simulation_module.py`: synthetic hazard/vulnerability generation and stress-test scenarios
- `optimization_module.py`: Pyomo model and summary tables
- `comparison_module.py`: blanket baseline, optimized-vs-blanket comparison, budget sensitivity, scenario stress tests
- `runtime_module.py`: runtime benchmarks on both sampled real grids and synthetic scalability instances
- `paper_analysis.py`: publication-style helpers used by the notebooks
- `utils.py`: Altair chart helpers
- `REVIEWER_ALIGNMENT.md`: audit note mapping reviewer comments to code changes
- `notebooks/01_blanket_vs_optimized.ipynb`: publication-style blanket-vs-optimized comparison notebook
- `notebooks/02_runtime_scaling.ipynb`: publication-style runtime notebook

## Run locally

1. Create and activate a virtual environment.
2. Install the requirements:

```bash
pip install -r requirements.txt
```

3. Launch the app:

```bash
streamlit run app.py
```

## Notes for the paper

- Groups should be described as analyst-defined policy partitions over pixels.
- The fairness constraint now operates on cost-weighted group allocations.
- The default fairness metric is per-capita spend, with optional absolute-spend and per-need variants.
- The high-vulnerability targeting rule is dimensionally consistent because both sides are in spending units.
- Under exact spending, the spend-share constraint is equivalent to a share of the budget.
