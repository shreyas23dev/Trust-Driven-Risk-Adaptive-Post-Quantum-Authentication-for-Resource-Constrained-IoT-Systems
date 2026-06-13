from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from simulator.gateway import ExperimentRunner


if __name__ == "__main__":
    runner = ExperimentRunner()
    df = runner.run_threshold_sensitivity(save=True)
    best_row = df.sort_values(["mean_tpr", "mean_total_energy_uj"], ascending=[False, True]).iloc[0]
    print("Threshold sensitivity complete.")
    print(
        f"Best τ by high-TPR/low-energy ordering: {best_row['tau']:.2f} "
        f"(TPR={best_row['mean_tpr']:.3f}, Energy={best_row['mean_total_energy_uj']:.2f} µJ)"
    )
