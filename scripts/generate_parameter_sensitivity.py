from pathlib import Path
import os
import sys


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib_cache"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optimization_module import ModelConfig, default_aid_types
from paper_analysis import (
    plot_parameter_sensitivity,
    run_parameter_sensitivity_experiment,
)


PAPER_DIR = ROOT / "Djavan_core_paper_4_applied_optimization_v2"
FIGURE_DIR = PAPER_DIR / "figures"
NOTEBOOK_DIR = ROOT / "notebooks"


def main() -> None:
    aid_types = default_aid_types()
    config = ModelConfig(
        budgets=[1_000_000.0, 500_000.0, 300_000.0],
        solver_name="appsi_highs",
        budget_mode="exact",
        equity_mode="per_capita_spend",
        equity_tolerance=5.0,
        high_vulnerability_threshold=0.70,
        high_vulnerability_budget_share=0.2,
        early_bonus=0.1,
    )

    sensitivity_df = run_parameter_sensitivity_experiment(
        base_dir=ROOT,
        aid_types=aid_types,
        config=config,
        scenario_id=1,
        scenario_seed=1234,
        group_method="x_bands",
        num_groups=10,
        drop_zero_population=False,
        verbose=True,
    )

    NOTEBOOK_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)
    sensitivity_df.to_csv(NOTEBOOK_DIR / "parameter_sensitivity_summary.csv", index=False)

    fig = plot_parameter_sensitivity(sensitivity_df)
    fig.savefig(FIGURE_DIR / "parameter_sensitivity.png", dpi=300, bbox_inches="tight")

    print(sensitivity_df)
    print(f"Wrote {FIGURE_DIR / 'parameter_sensitivity.png'}")
    print(f"Wrote {NOTEBOOK_DIR / 'parameter_sensitivity_summary.csv'}")


if __name__ == "__main__":
    main()
