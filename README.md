# Aid Allocation Optimizer

This project the anticipatory-aid allocation workflow for Purba Medinipur.

## Main files

- `app.py`: one-page Streamlit app
- `data_module.py`: raster + shapefile loading and group construction
- `simulation_module.py`: synthetic hazard/vulnerability generation and stress-test scenarios
- `optimization_module.py`: Pyomo model and summary tables
- `comparison_module.py`: blanket baseline, optimized-vs-blanket comparison, budget sensitivity, scenario stress tests
- `runtime_module.py`: runtime benchmarks on both sampled real grids and synthetic scalability instances
- `paper_analysis.py`: helpers used by the notebooks
- `utils.py`: Altair chart helpers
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
