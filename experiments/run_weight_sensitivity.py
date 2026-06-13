from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from simulator.gateway import ExperimentRunner


if __name__ == "__main__":
    runner = ExperimentRunner()
    df = runner.run_weight_sensitivity(save=True)
    runner._plot_weight_sensitivity_heatmap(df)
    best_row = df.sort_values(["mean_tpr", "mean_total_energy_uj"], ascending=[False, True]).iloc[0]
    print("Weight sensitivity complete.")
    print(
        "Best weight/lambda combination: "
        f"({best_row['alpha']:.2f}, {best_row['beta']:.2f}, {best_row['gamma']:.2f}), "
        f"λ={best_row['lambda']:.2f}, TPR={best_row['mean_tpr']:.3f}"
    )
