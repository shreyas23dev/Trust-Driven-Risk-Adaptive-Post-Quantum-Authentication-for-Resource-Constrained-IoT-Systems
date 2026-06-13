from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from simulator.gateway import ExperimentRunner


if __name__ == "__main__":
    runner = ExperimentRunner()
    baseline_data = runner.run_baseline_comparison(save=True)
    runner._plot_energy_comparison(baseline_data["summaries"])
    runner._plot_baseline_latency(baseline_data["summaries"])
    print("Baseline comparison complete.")
    print(
        f"Selected fixed interval: K={baseline_data['best_fixed']['k']} | "
        f"Selected anomaly threshold: {baseline_data['best_anomaly']['threshold']:.2f}"
    )
