from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from simulator.gateway import ExperimentRunner


if __name__ == "__main__":
    runner = ExperimentRunner()
    df = runner.run_lambda_sensitivity(save=True)
    for _, row in df.iterrows():
        if row["mean_tpr"] < 0.10:
            print(
                f"WARNING: lambda={row['lambda']:.1f} gives TPR={row['mean_tpr']:.4f} "
                "— NOT suitable for security-critical deployment"
            )
    best_row = df.sort_values(["mean_tpr", "mean_total_energy_uj"], ascending=[False, True]).iloc[0]
    print("Lambda sensitivity complete.")
    print(
        f"Best λ by high-TPR/low-energy ordering: {best_row['lambda']:.2f} "
        f"(TPR={best_row['mean_tpr']:.3f}, FPR={best_row['mean_fpr']:.3f})"
    )
