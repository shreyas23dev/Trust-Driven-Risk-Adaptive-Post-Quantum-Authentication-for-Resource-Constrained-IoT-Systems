from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from config import (
    AES_TOTAL_MS,
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    DEFAULT_GAMMA,
    DEFAULT_LAMBDA,
    DEFAULT_TAU,
    E_AES_UJ,
    E_MLKEM_UJ,
    MLKEM_TOTAL_MS,
)
from simulator.gateway import ExperimentRunner


if __name__ == "__main__":
    print("Running main experiment...")
    print("Hardware: ARM Cortex-M4 @ 168MHz")
    print(f"ML-KEM-512 cost: {MLKEM_TOTAL_MS:.2f} ms = {E_MLKEM_UJ:.4f} µJ")
    print(f"AES-128 cost: {AES_TOTAL_MS:.2f} ms = {E_AES_UJ:.4f} µJ")
    print(f"PQC/AES energy ratio: {E_MLKEM_UJ / E_AES_UJ:.1f}x")

    runner = ExperimentRunner()
    outputs = runner.run_main_experiment()
    table = outputs["main_table"]
    proposed = table[table["system"].astype(str).str.startswith("Proposed")].iloc[0]

    print("===== FINAL RESULTS SUMMARY =====")
    print("Hardware baseline: ARM Cortex-M4 @ 168MHz, STM32F407")
    print(f"ML-KEM-512 total: {MLKEM_TOTAL_MS:.2f} ms, {E_MLKEM_UJ:.4f} µJ")
    print(f"AES-128-CBC:      {AES_TOTAL_MS:.2f} ms, {E_AES_UJ:.4f} µJ")
    print(f"Energy ratio:     {E_MLKEM_UJ / E_AES_UJ:.1f}x")
    print()
    print("System                  | Energy (µJ) | TPR   | FPR   | PQC Rate")
    print("------------------------|-------------|-------|-------|----------")
    for _, row in table.iterrows():
        fpr_display = "N/A" if isinstance(row["fpr"], float) and math.isnan(row["fpr"]) else f"{row['fpr']:.3f}"
        print(
            f"{str(row['system'])[:24]:24} | "
            f"{row['total_energy_uj']:11.2f} | "
            f"{row['tpr']:.3f} | "
            f"{fpr_display:>5} | "
            f"{row['pqc_invocation_rate']:.3f}"
        )
    print()
    print(f"Proposed vs Always-PQC energy saving: {proposed['energy_saving_pct']:.1f}%")
    print(
        "Recommended config: "
        f"τ={DEFAULT_TAU:.2f}, α={DEFAULT_ALPHA:.2f}, β={DEFAULT_BETA:.2f}, "
        f"γ={DEFAULT_GAMMA:.2f}, λ={DEFAULT_LAMBDA:.2f}"
    )
    print("==================================")
