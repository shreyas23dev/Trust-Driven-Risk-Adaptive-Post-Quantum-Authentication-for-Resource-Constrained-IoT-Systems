from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from config import (
    ATTACK_A_SPIKE,
    ATTACK_C_SPIKE,
    ATTACK_DURATION_TX,
    ATTACK_PROBABILITY,
    ATTACK_S_DEGRADATION,
    ATTACK_TYPES,
    NBAIOT_DIR,
    NORMAL_A_RANGE,
    NORMAL_C_RANGE,
    NORMAL_S_RANGE,
)

LOGGER = logging.getLogger(__name__)
FEATURE_COLUMNS = ["HH_L5_weight", "HH_L5_mean", "HpHp_L5_covariance"]


def extract_trust_features(df_benign: pd.DataFrame, df_attack: pd.DataFrame) -> pd.DataFrame:
    features_benign = df_benign[FEATURE_COLUMNS].copy()
    minimum = features_benign.min()
    span = (features_benign.max() - minimum).replace(0, 1.0)

    def process(df: pd.DataFrame, is_attack_label: bool) -> pd.DataFrame:
        scaled = (df[FEATURE_COLUMNS] - minimum) / span
        result = pd.DataFrame(scaled.to_numpy(), columns=["raw_S", "raw_A", "raw_C"])
        result["S_i"] = result["raw_S"].clip(0, 1)
        result["A_i"] = (1 - result["raw_A"]).clip(0, 1)
        result["C_i"] = (1 - result["raw_C"]).clip(0, 1)
        result["is_attack"] = is_attack_label
        return result[["S_i", "A_i", "C_i", "is_attack"]]

    benign_processed = process(features_benign, False)
    n_attack = max(1, int(len(benign_processed) * ATTACK_PROBABILITY / (1 - ATTACK_PROBABILITY)))
    attack_subset = df_attack[FEATURE_COLUMNS].sample(
        n=min(n_attack, len(df_attack)),
        random_state=42,
        replace=len(df_attack) < n_attack,
    )
    attack_processed = process(attack_subset, True)
    return (
        pd.concat([benign_processed, attack_processed], ignore_index=True)
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )


def _planned_attack_windows(
    tx_per_device: int,
    attack_fraction: float,
    attack_duration: int,
    rng: np.random.Generator,
) -> list[tuple[int, int, str]]:
    total_attack_txs = max(attack_duration, int(round(tx_per_device * attack_fraction)))
    window_count = max(1, int(round(total_attack_txs / attack_duration)))
    candidate_starts = list(range(0, max(1, tx_per_device - attack_duration + 1)))
    selected: list[tuple[int, int, str]] = []

    while candidate_starts and len(selected) < window_count:
        start = int(rng.choice(candidate_starts))
        selected.append((start, start + attack_duration - 1, str(rng.choice(ATTACK_TYPES))))
        candidate_starts = [
            value
            for value in candidate_starts
            if value > start + attack_duration - 1 or value + attack_duration - 1 < start
        ]

    selected.sort(key=lambda item: item[0])
    return selected


def generate_synthetic_traffic(
    n_devices: int,
    tx_per_device: int,
    attack_prob: float,
    attack_duration: int,
    seed: int = 42,
) -> dict[int, list[dict[str, float | bool | int | str | None]]]:
    rng = np.random.default_rng(seed)
    all_data: dict[int, list[dict[str, float | bool | int | str | None]]] = {}
    for dev_id in range(n_devices):
        attack_windows = _planned_attack_windows(tx_per_device, attack_prob, attack_duration, rng)
        transmissions: list[dict[str, float | bool | int | str | None]] = []
        current_window_idx = 0
        current_window = attack_windows[current_window_idx] if attack_windows else None
        for tx_id in range(tx_per_device):
            is_attack = False
            attack_type = None
            if current_window and current_window[0] <= tx_id <= current_window[1]:
                is_attack = True
                attack_type = current_window[2]
            if current_window and tx_id > current_window[1]:
                current_window_idx += 1
                current_window = (
                    attack_windows[current_window_idx] if current_window_idx < len(attack_windows) else None
                )
                if current_window and current_window[0] <= tx_id <= current_window[1]:
                    is_attack = True
                    attack_type = current_window[2]

            if is_attack:
                S_i = rng.uniform(max(0.0, NORMAL_S_RANGE[0] - ATTACK_S_DEGRADATION), 0.70)
                A_i = rng.uniform(ATTACK_A_SPIKE, 0.90)
                C_i = rng.uniform(ATTACK_C_SPIKE - 0.10, 0.80)
            else:
                S_i = rng.uniform(*NORMAL_S_RANGE)
                A_i = rng.uniform(*NORMAL_A_RANGE)
                C_i = rng.uniform(*NORMAL_C_RANGE)

            transmissions.append(
                {
                    "tx_id": tx_id,
                    "S_i": float(S_i),
                    "A_i": float(A_i),
                    "C_i": float(C_i),
                    "is_attack": is_attack,
                    "attack_type": attack_type,
                }
            )
        all_data[dev_id] = transmissions
    return all_data


class AttackInjector:
    def __init__(self, dataset_dir: str | Path | None = None) -> None:
        self.dataset_dir = Path(dataset_dir or NBAIOT_DIR)

    def load_or_generate(
        self,
        n_devices: int,
        tx_per_device: int,
        attack_prob: float = ATTACK_PROBABILITY,
        attack_duration: int = ATTACK_DURATION_TX,
        seed: int = 42,
    ) -> tuple[dict[int, list[dict[str, float | bool | int | str | None]]], str]:
        try:
            if self._dataset_available():
                return self._load_nbaiot_traffic(n_devices, tx_per_device, attack_prob, attack_duration, seed), "nbaiot"
        except Exception as exc:
            LOGGER.warning("Falling back to synthetic traffic because N-BaIoT loading failed: %s", exc)

        return generate_synthetic_traffic(n_devices, tx_per_device, attack_prob, attack_duration, seed), "synthetic"

    def _dataset_available(self) -> bool:
        return self.dataset_dir.exists() and any(self.dataset_dir.rglob("*.csv"))

    def _load_nbaiot_traffic(
        self,
        n_devices: int,
        tx_per_device: int,
        attack_prob: float,
        attack_duration: int,
        seed: int,
    ) -> dict[int, list[dict[str, float | bool | int | str | None]]]:
        pools = self._build_real_feature_pools()
        if not pools:
            raise FileNotFoundError("No valid N-BaIoT device folders were found.")

        rng = np.random.default_rng(seed)
        all_data: dict[int, list[dict[str, float | bool | int | str | None]]] = {}
        for dev_id in range(n_devices):
            benign_pool, attack_pool = pools[dev_id % len(pools)]
            attack_windows = _planned_attack_windows(tx_per_device, attack_prob, attack_duration, rng)
            transmissions: list[dict[str, float | bool | int | str | None]] = []
            current_window_idx = 0
            current_window = attack_windows[current_window_idx] if attack_windows else None
            for tx_id in range(tx_per_device):
                is_attack = bool(current_window and current_window[0] <= tx_id <= current_window[1])
                attack_type = current_window[2] if is_attack else None
                if is_attack:
                    row = attack_pool.iloc[int(rng.integers(0, len(attack_pool)))]
                else:
                    row = benign_pool.iloc[int(rng.integers(0, len(benign_pool)))]

                transmissions.append(
                    {
                        "tx_id": tx_id,
                        "S_i": float(row["S_i"]),
                        "A_i": float(row["A_i"]),
                        "C_i": float(row["C_i"]),
                        "is_attack": is_attack,
                        "attack_type": attack_type,
                    }
                )

                if current_window and tx_id >= current_window[1]:
                    current_window_idx += 1
                    current_window = (
                        attack_windows[current_window_idx] if current_window_idx < len(attack_windows) else None
                    )

            all_data[dev_id] = transmissions
        return all_data

    def _build_real_feature_pools(self) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
        device_dirs = [path for path in sorted(self.dataset_dir.iterdir()) if path.is_dir()]
        pools: list[tuple[pd.DataFrame, pd.DataFrame]] = []
        for device_dir in device_dirs[:3]:
            benign_files = list(self._find_csvs(device_dir, "benign"))
            attack_files = list(self._find_csvs(device_dir, "attack"))
            if not benign_files or not attack_files:
                continue

            benign_df = pd.concat([self._read_csv_sample(path) for path in benign_files], ignore_index=True)
            attack_df = pd.concat([self._read_csv_sample(path) for path in attack_files], ignore_index=True)
            combined = extract_trust_features(benign_df, attack_df)
            benign_pool = combined.loc[~combined["is_attack"], ["S_i", "A_i", "C_i"]].reset_index(drop=True)
            attack_pool = combined.loc[combined["is_attack"], ["S_i", "A_i", "C_i"]].reset_index(drop=True)
            if not benign_pool.empty and not attack_pool.empty:
                pools.append((benign_pool, attack_pool))

        return pools

    def _find_csvs(self, device_dir: Path, label: str) -> Iterable[Path]:
        direct_dir = device_dir / label
        if direct_dir.exists():
            yield from direct_dir.rglob("*.csv")
            return
        for path in device_dir.rglob("*.csv"):
            if label.lower() in {part.lower() for part in path.parts}:
                yield path

    @staticmethod
    def _read_csv_sample(path: Path, sample_rows: int = 5000) -> pd.DataFrame:
        df = pd.read_csv(path)
        missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        if len(df) > sample_rows:
            df = df.sample(n=sample_rows, random_state=42)
        return df[FEATURE_COLUMNS].copy()
