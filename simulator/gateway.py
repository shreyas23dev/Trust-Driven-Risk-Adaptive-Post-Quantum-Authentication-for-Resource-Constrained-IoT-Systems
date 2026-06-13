from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    ANOMALY_THRESHOLDS,
    ATTACK_DURATION_TX,
    ATTACK_PROBABILITY,
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    DEFAULT_GAMMA,
    DEFAULT_LAMBDA,
    DEFAULT_TAU,
    E_MLKEM_UJ,
    FIGURE_DPI,
    FIGURES_DIR,
    FIXED_INTERVAL_K_VALUES,
    LAMBDA_VALUES,
    N_DEVICES,
    PLOT_FONT_SIZE,
    PLOT_STYLE,
    REPRESENTATIVE_DEVICE_ID,
    RESULT_TABLE_COLUMNS,
    RESULTS_DIR,
    SEED_RUNS,
    TAU_VALUES,
    TOTAL_TRANSMISSIONS,
    TRANSMISSIONS_PER_DEVICE,
    WEIGHT_CONFIGS,
    ensure_output_dirs,
)
from .attack_injector import AttackInjector
from .device import IoTDevice
from .trust_engine import count_oscillations


@dataclass
class SimulationResult:
    system: str
    label: str
    seed: int
    traffic_source: str
    config: dict[str, Any]
    metrics: dict[str, float]
    energy_breakdown: dict[str, float]
    representative_history: dict[str, list[float | int]]


class Gateway:
    def __init__(
        self,
        system_name: str,
        alpha: float = DEFAULT_ALPHA,
        beta: float = DEFAULT_BETA,
        gamma: float = DEFAULT_GAMMA,
        lambda_smooth: float = DEFAULT_LAMBDA,
        tau: float = DEFAULT_TAU,
        fixed_interval_k: int | None = None,
        anomaly_threshold: float | None = None,
        representative_device_id: int = REPRESENTATIVE_DEVICE_ID,
    ) -> None:
        self.system_name = system_name
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lambda_smooth = lambda_smooth
        self.tau = tau
        self.fixed_interval_k = fixed_interval_k
        self.anomaly_threshold = anomaly_threshold
        self.representative_device_id = representative_device_id
        assert abs(alpha + beta + gamma - 1.0) < 1e-6
        assert 0.0 < lambda_smooth <= 1.0

    def simulate(
        self,
        traffic_by_device: dict[int, list[dict[str, Any]]],
        seed: int,
        traffic_source: str,
    ) -> SimulationResult:
        devices = {
            device_id: IoTDevice(
                device_id=device_id,
                alpha=self.alpha,
                beta=self.beta,
                gamma=self.gamma,
                lambda_smooth=self.lambda_smooth,
                tau=self.tau,
            )
            for device_id in traffic_by_device
        }

        total_energy_uj = 0.0
        pqc_invocation_count = 0
        attack_triggered_tx = 0
        benign_triggered_tx = 0
        total_attack_tx = 0
        total_benign_tx = 0
        trust_scores: list[float] = []
        latency_samples: list[float] = []
        energy_breakdown = {"aes": 0.0, "hmac": 0.0, "pqc": 0.0}

        for device_id, transmissions in traffic_by_device.items():
            active_attack = False
            attack_start_tx = 0
            attack_detected = False
            device = devices[device_id]

            for index, transmission in enumerate(transmissions):
                current_is_attack = bool(transmission["is_attack"])
                if current_is_attack and not active_attack:
                    active_attack = True
                    attack_start_tx = int(transmission["tx_id"])
                    attack_detected = False

                event = device.process_transmission(
                    transmission=transmission,
                    system_name=self.system_name,
                    fixed_interval_k=self.fixed_interval_k,
                    anomaly_threshold=self.anomaly_threshold,
                )

                total_energy_uj += float(event["energy_total_uj"])
                energy_breakdown["aes"] += float(event["aes_energy_uj"])
                energy_breakdown["hmac"] += float(event["hmac_energy_uj"])
                energy_breakdown["pqc"] += float(event["pqc_energy_uj"])
                trust_scores.append(float(event["trust"]))

                if bool(event["pqc_triggered"]):
                    pqc_invocation_count += 1
                    if current_is_attack:
                        attack_triggered_tx += 1
                    else:
                        benign_triggered_tx += 1

                if current_is_attack:
                    total_attack_tx += 1
                    if bool(event["pqc_triggered"]) and not attack_detected:
                        latency_samples.append(int(transmission["tx_id"]) - attack_start_tx)
                        attack_detected = True
                else:
                    total_benign_tx += 1

                next_is_attack = (
                    bool(transmissions[index + 1]["is_attack"]) if index + 1 < len(transmissions) else False
                )
                if active_attack and current_is_attack and not next_is_attack:
                    if not attack_detected:
                        latency_samples.append(float(ATTACK_DURATION_TX))
                    active_attack = False

        always_pqc_energy = TOTAL_TRANSMISSIONS * E_MLKEM_UJ
        tpr = attack_triggered_tx / total_attack_tx if total_attack_tx else 0.0
        fpr = benign_triggered_tx / total_benign_tx if total_benign_tx else 0.0
        if self.system_name == "always_pqc":
            fpr = float("nan")

        metrics = {
            "total_energy_uj": total_energy_uj,
            "energy_per_tx_uj": total_energy_uj / TOTAL_TRANSMISSIONS,
            "pqc_invocation_count": float(pqc_invocation_count),
            "pqc_invocation_rate": pqc_invocation_count / TOTAL_TRANSMISSIONS,
            "energy_saving_vs_always_pqc_pct": (1 - total_energy_uj / always_pqc_energy) * 100,
            "true_positive_rate": tpr,
            "false_positive_rate": fpr,
            "false_negative_rate": 1 - tpr,
            "detection_latency_tx": float(np.mean(latency_samples)) if latency_samples else float(ATTACK_DURATION_TX),
            "mean_trust_score": float(np.mean(trust_scores)) if trust_scores else 0.0,
            "min_trust_score": float(np.min(trust_scores)) if trust_scores else 0.0,
            "trust_score_std": float(np.std(trust_scores, ddof=0)) if trust_scores else 0.0,
            "oscillation_count": float(sum(count_oscillations(device.trust_history) for device in devices.values())),
        }
        if self.system_name == "always_aes":
            metrics["detection_latency_tx"] = float("nan")

        representative = devices[self.representative_device_id]
        return SimulationResult(
            system=self.system_name,
            label=_system_label(self.system_name, self.fixed_interval_k, self.anomaly_threshold),
            seed=seed,
            traffic_source=traffic_source,
            config={
                "tau": self.tau,
                "alpha": self.alpha,
                "beta": self.beta,
                "gamma": self.gamma,
                "lambda": self.lambda_smooth,
                "fixed_interval_k": self.fixed_interval_k,
                "anomaly_threshold": self.anomaly_threshold,
            },
            metrics=metrics,
            energy_breakdown=energy_breakdown,
            representative_history={
                "tx_id": list(range(len(representative.trust_history))),
                "trust": representative.trust_history,
                "instant_trust": representative.instantaneous_history,
                "pqc": representative.pqc_history,
                "attack": representative.attack_history,
                "anomaly": representative.anomaly_history,
                "energy": representative.energy_history,
            },
        )


class ExperimentRunner:
    def __init__(self, seeds: list[int] | None = None) -> None:
        ensure_output_dirs()
        self.seeds = seeds or SEED_RUNS
        self.injector = AttackInjector()
        self._traffic_cache: dict[int, tuple[dict[int, list[dict[str, Any]]], str]] = {}
        _configure_plotting()

    def run_main_experiment(self) -> dict[str, Any]:
        threshold_df = self.run_threshold_sensitivity(save=True)
        weight_df = self.run_weight_sensitivity(save=True)
        lambda_df = self.run_lambda_sensitivity(save=True)
        baseline_data = self.run_baseline_comparison(save=True)
        tradeoff_df = self._run_tradeoff_sweep(save=True)

        proposed_runs = self.run_system_across_seeds(
            system_name="proposed",
            alpha=DEFAULT_ALPHA,
            beta=DEFAULT_BETA,
            gamma=DEFAULT_GAMMA,
            lambda_smooth=DEFAULT_LAMBDA,
            tau=DEFAULT_TAU,
        )

        self._plot_energy_comparison(baseline_data["summaries"])
        self._plot_threshold_curves(threshold_df.copy())
        self._plot_tradeoff_scatter(tradeoff_df)
        self._plot_trust_evolution(proposed_runs[0])
        self._plot_weight_sensitivity_heatmap(weight_df)
        self._plot_baseline_latency(baseline_data["summaries"])
        self._plot_pqc_invocation_rate(proposed_runs[0])
        self._plot_energy_breakdown(proposed_runs, baseline_data["always_pqc_runs"])

        main_table = self._build_main_results_table(baseline_data=baseline_data, proposed_runs=proposed_runs)
        main_table.to_csv(RESULTS_DIR / "main_results_table.csv", index=False)
        self._write_latex_table(main_table, RESULTS_DIR / "main_results_table.tex")

        return {
            "threshold_df": threshold_df,
            "weight_df": weight_df,
            "lambda_df": lambda_df,
            "tradeoff_df": tradeoff_df,
            "baseline_data": baseline_data,
            "proposed_runs": proposed_runs,
            "main_table": main_table,
        }

    def run_threshold_sensitivity(self, save: bool = True) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for tau in TAU_VALUES:
            runs = self.run_system_across_seeds(
                system_name="proposed",
                alpha=DEFAULT_ALPHA,
                beta=DEFAULT_BETA,
                gamma=DEFAULT_GAMMA,
                lambda_smooth=DEFAULT_LAMBDA,
                tau=tau,
            )
            summary, std = summarize_runs(runs)
            rows.append(
                {
                    "tau": tau,
                    "mean_total_energy_uj": summary["total_energy_uj"],
                    "std_total_energy_uj": std["total_energy_uj"],
                    "mean_tpr": summary["true_positive_rate"],
                    "mean_fpr": summary["false_positive_rate"],
                    "mean_fnr": summary["false_negative_rate"],
                    "mean_pqc_rate": summary["pqc_invocation_rate"],
                    "mean_latency": summary["detection_latency_tx"],
                }
            )

        df = pd.DataFrame(rows)
        if save:
            df.to_csv(RESULTS_DIR / "threshold_sensitivity.csv", index=False)
        return df

    def run_weight_sensitivity(self, save: bool = True) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for alpha, beta, gamma in WEIGHT_CONFIGS:
            for lambda_value in LAMBDA_VALUES:
                runs = self.run_system_across_seeds(
                    system_name="proposed",
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                    lambda_smooth=lambda_value,
                    tau=DEFAULT_TAU,
                )
                summary, std = summarize_runs(runs)
                rows.append(
                    {
                        "alpha": alpha,
                        "beta": beta,
                        "gamma": gamma,
                        "lambda": lambda_value,
                        "mean_tpr": summary["true_positive_rate"],
                        "std_tpr": std["true_positive_rate"],
                        "mean_total_energy_uj": summary["total_energy_uj"],
                        "mean_fpr": summary["false_positive_rate"],
                    }
                )

        df = pd.DataFrame(rows)
        if save:
            df.to_csv(RESULTS_DIR / "weight_lambda_sensitivity.csv", index=False)
        return df

    def run_lambda_sensitivity(self, save: bool = True) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for lambda_value in LAMBDA_VALUES:
            runs = self.run_system_across_seeds(
                system_name="proposed",
                alpha=DEFAULT_ALPHA,
                beta=DEFAULT_BETA,
                gamma=DEFAULT_GAMMA,
                lambda_smooth=lambda_value,
                tau=DEFAULT_TAU,
            )
            summary, std = summarize_runs(runs)
            rows.append(
                {
                    "lambda": lambda_value,
                    "mean_total_energy_uj": summary["total_energy_uj"],
                    "std_total_energy_uj": std["total_energy_uj"],
                    "mean_tpr": summary["true_positive_rate"],
                    "std_tpr": std["true_positive_rate"],
                    "mean_fpr": summary["false_positive_rate"],
                    "mean_latency": summary["detection_latency_tx"],
                }
            )

        df = pd.DataFrame(rows)
        if save:
            df.to_csv(RESULTS_DIR / "lambda_sensitivity.csv", index=False)
        return df

    def run_baseline_comparison(self, save: bool = True) -> dict[str, Any]:
        always_pqc_runs = self.run_system_across_seeds("always_pqc")
        always_aes_runs = self.run_system_across_seeds("always_aes")

        fixed_candidates = []
        for interval in FIXED_INTERVAL_K_VALUES:
            runs = self.run_system_across_seeds("fixed_interval", fixed_interval_k=interval)
            summary, std = summarize_runs(runs)
            fixed_candidates.append({"k": interval, "runs": runs, "summary": summary, "std": std})
        best_fixed = max(
            fixed_candidates,
            key=lambda item: (
                item["summary"]["true_positive_rate"] - item["summary"]["false_positive_rate"],
                -item["summary"]["total_energy_uj"],
            ),
        )

        anomaly_candidates = []
        for threshold in ANOMALY_THRESHOLDS:
            runs = self.run_system_across_seeds("anomaly_only", anomaly_threshold=threshold)
            summary, std = summarize_runs(runs)
            anomaly_candidates.append({"threshold": threshold, "runs": runs, "summary": summary, "std": std})
        best_anomaly = max(
            anomaly_candidates,
            key=lambda item: (
                item["summary"]["true_positive_rate"] - item["summary"]["false_positive_rate"],
                -item["summary"]["total_energy_uj"],
            ),
        )

        proposed_runs = self.run_system_across_seeds(
            "proposed",
            alpha=DEFAULT_ALPHA,
            beta=DEFAULT_BETA,
            gamma=DEFAULT_GAMMA,
            lambda_smooth=DEFAULT_LAMBDA,
            tau=DEFAULT_TAU,
        )

        summaries = [
            build_summary_record(always_pqc_runs, "Always-On PQC"),
            build_summary_record(always_aes_runs, "Always-On AES"),
            build_summary_record(best_fixed["runs"], f"Fixed-Interval (K={best_fixed['k']})"),
            build_summary_record(best_anomaly["runs"], f"Anomaly-Only (t={best_anomaly['threshold']:.2f})"),
            build_summary_record(proposed_runs, f"Proposed (τ={DEFAULT_TAU:.2f})"),
        ]

        if save:
            pd.DataFrame(summaries).to_csv(RESULTS_DIR / "baseline_comparison.csv", index=False)

        return {
            "always_pqc_runs": always_pqc_runs,
            "always_aes_runs": always_aes_runs,
            "fixed_candidates": fixed_candidates,
            "best_fixed": best_fixed,
            "best_anomaly": best_anomaly,
            "proposed_runs": proposed_runs,
            "summaries": summaries,
        }

    def run_system_across_seeds(
        self,
        system_name: str,
        alpha: float = DEFAULT_ALPHA,
        beta: float = DEFAULT_BETA,
        gamma: float = DEFAULT_GAMMA,
        lambda_smooth: float = DEFAULT_LAMBDA,
        tau: float = DEFAULT_TAU,
        fixed_interval_k: int | None = None,
        anomaly_threshold: float | None = None,
    ) -> list[SimulationResult]:
        results: list[SimulationResult] = []
        for seed in self.seeds:
            traffic, traffic_source = self._traffic_for_seed(seed)
            gateway = Gateway(
                system_name=system_name,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                lambda_smooth=lambda_smooth,
                tau=tau,
                fixed_interval_k=fixed_interval_k,
                anomaly_threshold=anomaly_threshold,
            )
            results.append(gateway.simulate(traffic_by_device=traffic, seed=seed, traffic_source=traffic_source))
        return results

    def _traffic_for_seed(self, seed: int) -> tuple[dict[int, list[dict[str, Any]]], str]:
        if seed not in self._traffic_cache:
            self._traffic_cache[seed] = self.injector.load_or_generate(
                n_devices=N_DEVICES,
                tx_per_device=TRANSMISSIONS_PER_DEVICE,
                attack_prob=ATTACK_PROBABILITY,
                attack_duration=ATTACK_DURATION_TX,
                seed=seed,
            )
        return self._traffic_cache[seed]

    def _run_tradeoff_sweep(self, save: bool = True) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for alpha, beta, gamma in WEIGHT_CONFIGS:
            for tau in TAU_VALUES:
                runs = self.run_system_across_seeds(
                    system_name="proposed",
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                    lambda_smooth=DEFAULT_LAMBDA,
                    tau=tau,
                )
                summary, _ = summarize_runs(runs)
                rows.append(
                    {
                        "alpha": alpha,
                        "beta": beta,
                        "gamma": gamma,
                        "tau": tau,
                        "total_energy_uj": summary["total_energy_uj"],
                        "true_positive_rate": summary["true_positive_rate"],
                        "false_positive_rate": summary["false_positive_rate"],
                    }
                )

        df = pd.DataFrame(rows)
        if save:
            df.to_csv(RESULTS_DIR / "tradeoff_points.csv", index=False)
        return df

    def _plot_energy_comparison(self, summaries: list[dict[str, Any]]) -> None:
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        labels = [row["system"] for row in summaries]
        values = [row["total_energy_uj"] for row in summaries]
        errors = [row["total_energy_std_uj"] for row in summaries]
        positions = np.arange(len(labels))
        palette = sns.color_palette("deep", len(labels))
        colors = [
            "#aaaaaa" if ("AES" in row["system"] and "PQC" not in row["system"]) else palette[index]
            for index, row in enumerate(summaries)
        ]
        ax.bar(positions, values, yerr=errors, color=colors, capsize=4)
        ax.set_yscale("log")
        ax.set_ylabel("Total Energy Consumption (µJ) — log scale")
        ax.set_xlabel("Authentication Strategy")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        for position, value in zip(positions, values):
            ax.text(position, value * 1.1, f"{value:.0f}", ha="center", va="bottom", fontsize=8)
        aes_index = next((index for index, label in enumerate(labels) if "AES" in label and "PQC" not in label), None)
        if aes_index is not None:
            ax.text(
                positions[aes_index],
                values[aes_index] * 1.6,
                "No PQC\n(baseline)",
                ha="center",
                va="bottom",
                fontsize=8,
                color="gray",
            )
        ax.text(0.99, 0.01, "Log scale", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, style="italic")
        fig.tight_layout()
        save_figure(fig, "fig1_energy_comparison")

    def _plot_threshold_curves(self, df: pd.DataFrame) -> None:
        tau_row = df.loc[np.isclose(df["tau"], DEFAULT_TAU)].iloc[0]

        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        ax.plot(df["tau"], df["mean_total_energy_uj"], marker="o")
        ax.axvline(DEFAULT_TAU, linestyle="--", color="red", label=f"Recommended τ={DEFAULT_TAU:.2f}")
        ax.annotate(f"τ={DEFAULT_TAU:.2f}", xy=(DEFAULT_TAU, tau_row["mean_total_energy_uj"]))
        ax.set_xlabel("Trust Threshold τ")
        ax.set_ylabel("Total Energy (µJ)")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, "fig2_energy_vs_threshold")

        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        ax.plot(df["tau"], df["mean_tpr"], marker="o", label="TPR")
        ax.axvline(DEFAULT_TAU, linestyle="--", color="red", label=f"Recommended τ={DEFAULT_TAU:.2f}")
        ax.set_xlabel("Trust Threshold τ")
        ax.set_ylabel("Attack Detection Rate (TPR)")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, "fig3_detection_vs_threshold")

        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        ax.plot(df["tau"], df["mean_fpr"], marker="o", color="orange", label="FPR")
        ax.axvline(DEFAULT_TAU, linestyle="--", color="red", label=f"Recommended τ={DEFAULT_TAU:.2f}")
        ax.set_xlabel("Trust Threshold τ")
        ax.set_ylabel("False Positive Rate")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, "fig4_fpr_vs_threshold")

    def _plot_tradeoff_scatter(self, df: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(6.8, 4.8))
        scatter = ax.scatter(
            df["total_energy_uj"],
            df["true_positive_rate"],
            c=df["tau"],
            cmap="viridis",
            edgecolor="black",
        )
        pareto_mask = is_pareto_efficient(df["total_energy_uj"].to_numpy(), df["true_positive_rate"].to_numpy())
        pareto_points = sorted(
            zip(
                df.loc[pareto_mask, "total_energy_uj"].to_numpy(),
                df.loc[pareto_mask, "true_positive_rate"].to_numpy(),
            )
        )
        if len(pareto_points) > 1:
            px, py = zip(*pareto_points)
            ax.plot(px, py, "k--", linewidth=1.2, label="Pareto Frontier", alpha=0.6)

        proposed_row = df[
            np.isclose(df["tau"], DEFAULT_TAU)
            & np.isclose(df["alpha"], DEFAULT_ALPHA)
            & np.isclose(df["beta"], DEFAULT_BETA)
            & np.isclose(df["gamma"], DEFAULT_GAMMA)
        ].iloc[0]
        ax.scatter(
            proposed_row["total_energy_uj"],
            proposed_row["true_positive_rate"],
            marker="*",
            s=220,
            color="red",
            label="Proposed",
        )
        ax.set_xlabel("Total Energy (µJ)")
        ax.set_ylabel("Detection Rate")
        ax.legend()
        fig.colorbar(scatter, ax=ax, label="Threshold τ")
        fig.tight_layout()
        save_figure(fig, "fig5_tradeoff_scatter")

    def _plot_trust_evolution(self, result: SimulationResult) -> None:
        history = result.representative_history
        tx = np.asarray(history["tx_id"])
        trust = np.asarray(history["trust"])
        instant_trust = np.asarray(history["instant_trust"])
        attack = np.asarray(history["attack"])
        pqc = np.asarray(history["pqc"])

        fig, ax = plt.subplots(figsize=(8.4, 4.6))
        ax.plot(
            tx,
            instant_trust,
            color="gray",
            alpha=0.35,
            linewidth=0.8,
            label="Instantaneous Trust (unsmoothed)",
            zorder=1,
        )
        ax.plot(tx, trust, label="Smoothed Trust Ti(t)", zorder=2, linewidth=1.5)
        ax.axhline(DEFAULT_TAU, color="red", linestyle="--", label=f"τ={DEFAULT_TAU:.2f}")
        for start, end in contiguous_regions(attack):
            ax.axvspan(start, end, color="red", alpha=0.12)
        trigger_points = tx[pqc == 1]
        trigger_values = trust[pqc == 1]
        ax.scatter(trigger_points, trigger_values, marker="v", color="black", s=30, label="PQC Trigger", zorder=3)
        ax.set_xlabel("Transmission Index")
        ax.set_ylabel("Trust Score Ti(t)")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, "fig6_trust_evolution")

    def _plot_weight_sensitivity_heatmap(self, df: pd.DataFrame) -> None:
        plot_df = df.copy()
        plot_df["weight_label"] = plot_df.apply(
            lambda row: f"({row['alpha']:.2f},{row['beta']:.2f},{row['gamma']:.2f})",
            axis=1,
        )
        pivot = plot_df.pivot(index="lambda", columns="weight_label", values="mean_tpr")
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
        for i, _lambda in enumerate(pivot.index):
            for j, _column in enumerate(pivot.columns):
                if pivot.iloc[i, j] < 0.10:
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor="red", lw=2))
        ax.set_xlabel("Weight Configuration (α,β,γ)")
        ax.set_ylabel("Smoothing Factor λ")
        ax.text(
            0.01,
            0.01,
            "Red border: TPR < 10% — operationally unsafe",
            transform=ax.transAxes,
            fontsize=7,
            color="red",
            verticalalignment="bottom",
        )
        fig.tight_layout()
        save_figure(fig, "fig7_weight_sensitivity_heatmap")

    def _plot_baseline_latency(self, summaries: list[dict[str, Any]]) -> None:
        labels = [row["system"] for row in summaries]
        detection = [row["true_positive_rate"] for row in summaries]
        raw_latency = [row["detection_latency_tx"] for row in summaries]
        latency_display = [
            0.0 if math.isnan(value) else max(value, 0.5)
            for value in raw_latency
        ]
        positions = np.arange(len(labels))
        width = 0.38

        fig, ax1 = plt.subplots(figsize=(8.2, 4.8))
        ax2 = ax1.twinx()
        ax1.bar(positions - width / 2, detection, width=width, label="Detection Rate", color="#4c72b0")
        latency_bars = ax2.bar(
            positions + width / 2,
            latency_display,
            width=width,
            label="Detection Latency",
            color="#dd8452",
            alpha=0.8,
        )
        ax1.set_ylabel("Detection Rate")
        ax2.set_ylabel("Detection Latency (transmissions)")
        ax1.set_xlabel("System")
        ax1.set_xticks(positions)
        ax1.set_xticklabels(labels, rotation=20, ha="right")
        ax2.invert_yaxis()

        for bar, actual_value, display_value in zip(latency_bars, raw_latency, latency_display):
            center = bar.get_x() + bar.get_width() / 2
            if math.isnan(actual_value):
                bar.set_hatch("//")
                bar.set_facecolor("#f0f0f0")
                ax2.text(center, 0.2, "N/A", ha="center", va="bottom", fontsize=8, color="gray")
            elif actual_value < 0.5:
                ax2.text(center, display_value + 0.15, "< 1 tx", ha="center", va="bottom", fontsize=8)

        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper center")
        fig.tight_layout()
        save_figure(fig, "fig8_baseline_comparison")

    def _plot_pqc_invocation_rate(self, result: SimulationResult) -> None:
        history = result.representative_history
        tx = np.asarray(history["tx_id"])
        pqc = np.asarray(history["pqc"], dtype=float)
        attack = np.asarray(history["attack"])
        rolling = pd.Series(pqc).rolling(window=20, min_periods=1).mean()

        fig, ax = plt.subplots(figsize=(8.4, 4.6))
        ax.plot(tx, rolling, label="Rolling PQC Invocation Rate")
        for start, end in contiguous_regions(attack):
            ax.axvspan(start, end, color="red", alpha=0.12)
        ax.set_xlabel("Transmission Index")
        ax.set_ylabel("PQC Invocation Rate (rolling avg)")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, "fig9_pqc_invocation_rate")

    def _plot_energy_breakdown(
        self,
        proposed_runs: list[SimulationResult],
        always_pqc_runs: list[SimulationResult],
    ) -> None:
        proposed_breakdown = average_breakdown(proposed_runs)
        always_pqc_breakdown = average_breakdown(always_pqc_runs)

        labels = ["Proposed", "Always-On PQC"]
        aes_values = [proposed_breakdown["aes"], always_pqc_breakdown["aes"]]
        hmac_values = [proposed_breakdown["hmac"], always_pqc_breakdown["hmac"]]
        pqc_values = [proposed_breakdown["pqc"], always_pqc_breakdown["pqc"]]
        positions = np.arange(len(labels))

        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.barh(positions, aes_values, label="AES", color="#4c72b0")
        ax.barh(positions, hmac_values, left=aes_values, label="HMAC", color="#55a868")
        ax.barh(
            positions,
            pqc_values,
            left=np.array(aes_values) + np.array(hmac_values),
            label="ML-KEM",
            color="#c44e52",
        )
        ax.set_yticks(positions)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Total Energy (µJ)")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, "fig10_energy_breakdown")

    def _build_main_results_table(
        self,
        baseline_data: dict[str, Any],
        proposed_runs: list[SimulationResult],
    ) -> pd.DataFrame:
        records = [
            to_table_record("Always-On PQC", baseline_data["always_pqc_runs"], None, None, None, None, None),
            to_table_record("Always-On AES", baseline_data["always_aes_runs"], None, None, None, None, None),
            to_table_record(
                f"Fixed-Interval (K={baseline_data['best_fixed']['k']})",
                baseline_data["best_fixed"]["runs"],
                None,
                None,
                None,
                None,
                None,
            ),
        ]

        k26_candidate = next((candidate for candidate in baseline_data["fixed_candidates"] if candidate["k"] == 26), None)
        if k26_candidate:
            records.append(
                to_table_record(
                    "Fixed-Interval (K=26, energy-matched)",
                    k26_candidate["runs"],
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            )

        records.extend(
            [
                to_table_record(
                    f"Anomaly-Only (t={baseline_data['best_anomaly']['threshold']:.2f})",
                    baseline_data["best_anomaly"]["runs"],
                    baseline_data["best_anomaly"]["threshold"],
                    None,
                    None,
                    None,
                    None,
                ),
                to_table_record(
                    f"Proposed (τ={DEFAULT_TAU:.2f})",
                    proposed_runs,
                    DEFAULT_TAU,
                    DEFAULT_ALPHA,
                    DEFAULT_BETA,
                    DEFAULT_GAMMA,
                    DEFAULT_LAMBDA,
                ),
            ]
        )

        return pd.DataFrame(records, columns=RESULT_TABLE_COLUMNS)

    @staticmethod
    def _write_latex_table(df: pd.DataFrame, output_path: Path) -> None:
        df_display = df.copy()
        for column in df_display.columns:
            if pd.api.types.is_float_dtype(df_display[column]):
                df_display[column] = df_display[column].apply(
                    lambda value: "---" if (isinstance(value, float) and math.isnan(value)) else value
                )

        latex = df_display.to_latex(
            index=False,
            escape=False,
            float_format=lambda value: f"{value:.4f}" if isinstance(value, (int, float)) else str(value),
            caption="Comparison of authentication systems across key metrics. "
            r"$^\dagger$ FPR not applicable for Always-On PQC. "
            r"$^\ddagger$ Always-On AES provides no quantum security.",
            label="tab:main_results",
            position="t",
        )
        output_path.write_text(latex, encoding="utf-8")


def summarize_runs(results: list[SimulationResult]) -> tuple[dict[str, float], dict[str, float]]:
    metrics_df = pd.DataFrame([result.metrics for result in results])
    mean_metrics = {column: float(metrics_df[column].mean()) for column in metrics_df.columns}
    std_metrics = {column: float(metrics_df[column].std(ddof=0)) for column in metrics_df.columns}
    return mean_metrics, std_metrics


def build_summary_record(results: list[SimulationResult], label: str) -> dict[str, Any]:
    summary, std = summarize_runs(results)
    return {
        "system": label,
        "total_energy_uj": summary["total_energy_uj"],
        "total_energy_std_uj": std["total_energy_uj"],
        "true_positive_rate": summary["true_positive_rate"],
        "false_positive_rate": summary["false_positive_rate"],
        "false_negative_rate": summary["false_negative_rate"],
        "detection_latency_tx": summary["detection_latency_tx"],
        "pqc_invocation_rate": summary["pqc_invocation_rate"],
        "energy_saving_vs_always_pqc_pct": summary["energy_saving_vs_always_pqc_pct"],
        "security_qualified": label != "Always-On AES",
    }


def to_table_record(
    system: str,
    runs: list[SimulationResult],
    tau: float | None,
    alpha: float | None,
    beta: float | None,
    gamma: float | None,
    lambda_value: float | None,
) -> dict[str, Any]:
    summary, _ = summarize_runs(runs)
    return {
        "system": system,
        "tau": tau,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "lambda": lambda_value,
        "total_energy_uj": summary["total_energy_uj"],
        "energy_saving_pct": summary["energy_saving_vs_always_pqc_pct"],
        "security_qualified": system != "Always-On AES",
        "tpr": summary["true_positive_rate"],
        "fpr": summary["false_positive_rate"],
        "fnr": summary["false_negative_rate"],
        "detection_latency_tx": summary["detection_latency_tx"],
        "pqc_invocation_rate": summary["pqc_invocation_rate"],
    }


def average_breakdown(results: list[SimulationResult]) -> dict[str, float]:
    components = ["aes", "hmac", "pqc"]
    return {
        component: float(np.mean([result.energy_breakdown[component] for result in results]))
        for component in components
    }


def contiguous_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    indices = np.where(mask == 1)[0]
    if len(indices) == 0:
        return []
    regions: list[tuple[int, int]] = []
    start = int(indices[0])
    end = int(indices[0])
    for index in indices[1:]:
        if int(index) == end + 1:
            end = int(index)
        else:
            regions.append((start, end))
            start = int(index)
            end = int(index)
    regions.append((start, end))
    return regions


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.canvas.manager = None
    fig.savefig(
        FIGURES_DIR / f"{stem}.pdf",
        bbox_inches="tight",
        metadata={"Title": stem.replace("_", " ").title(), "Author": "Trust-Driven PQC IoT Simulation"},
    )
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def is_pareto_efficient(costs: np.ndarray, tprs: np.ndarray) -> np.ndarray:
    is_efficient = np.ones(len(costs), dtype=bool)
    for i in range(len(costs)):
        for j in range(len(costs)):
            if i == j:
                continue
            if costs[j] <= costs[i] and tprs[j] >= tprs[i] and (costs[j] < costs[i] or tprs[j] > tprs[i]):
                is_efficient[i] = False
                break
    return is_efficient


def _system_label(system_name: str, fixed_interval_k: int | None, anomaly_threshold: float | None) -> str:
    if system_name == "always_pqc":
        return "Always-On PQC"
    if system_name == "always_aes":
        return "Always-On AES"
    if system_name == "fixed_interval":
        return f"Fixed-Interval (K={fixed_interval_k})"
    if system_name == "anomaly_only":
        return f"Anomaly-Only (t={anomaly_threshold:.2f})"
    return f"Proposed (τ={DEFAULT_TAU:.2f})"


def _configure_plotting() -> None:
    plt.style.use(PLOT_STYLE)
    plt.rcParams.update({"font.size": PLOT_FONT_SIZE})
