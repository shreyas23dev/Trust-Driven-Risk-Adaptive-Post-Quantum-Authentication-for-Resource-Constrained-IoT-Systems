from __future__ import annotations

from dataclasses import dataclass, field

from .crypto_layer import transaction_profile
from .trust_engine import compute_instantaneous_trust, update_smoothed_trust


@dataclass
class IoTDevice:
    device_id: int
    alpha: float
    beta: float
    gamma: float
    lambda_smooth: float
    tau: float
    initial_trust: float = 0.95
    trust_score: float = field(init=False)
    trust_history: list[float] = field(default_factory=list)
    instantaneous_history: list[float] = field(default_factory=list)
    pqc_history: list[int] = field(default_factory=list)
    attack_history: list[int] = field(default_factory=list)
    anomaly_history: list[float] = field(default_factory=list)
    energy_history: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        assert abs(self.alpha + self.beta + self.gamma - 1.0) < 1e-6
        assert 0.0 < self.lambda_smooth <= 1.0
        self.trust_score = self.initial_trust

    def process_transmission(
        self,
        transmission: dict[str, float | bool | int | str | None],
        system_name: str,
        fixed_interval_k: int | None = None,
        anomaly_threshold: float | None = None,
    ) -> dict[str, float | bool | int | str | None]:
        instant_trust = compute_instantaneous_trust(
            float(transmission["S_i"]),
            float(transmission["A_i"]),
            float(transmission["C_i"]),
            self.alpha,
            self.beta,
            self.gamma,
        )
        self.trust_score = update_smoothed_trust(self.trust_score, instant_trust, self.lambda_smooth)
        pqc_triggered = self._should_trigger(
            transmission=transmission,
            system_name=system_name,
            fixed_interval_k=fixed_interval_k,
            anomaly_threshold=anomaly_threshold,
        )
        profile = transaction_profile(system_name, pqc_triggered)

        self.instantaneous_history.append(instant_trust)
        self.trust_history.append(self.trust_score)
        self.pqc_history.append(int(pqc_triggered))
        self.attack_history.append(int(bool(transmission["is_attack"])))
        self.anomaly_history.append(float(transmission["A_i"]))
        self.energy_history.append(profile.total_energy_uj)

        return {
            "tx_id": int(transmission["tx_id"]),
            "trust": self.trust_score,
            "instant_trust": instant_trust,
            "pqc_triggered": pqc_triggered,
            "is_attack": bool(transmission["is_attack"]),
            "attack_type": transmission.get("attack_type"),
            "aes_energy_uj": profile.aes_energy_uj,
            "hmac_energy_uj": profile.hmac_energy_uj,
            "pqc_energy_uj": profile.pqc_energy_uj,
            "energy_total_uj": profile.total_energy_uj,
            "anomaly_score": float(transmission["A_i"]),
        }

    def _should_trigger(
        self,
        transmission: dict[str, float | bool | int | str | None],
        system_name: str,
        fixed_interval_k: int | None,
        anomaly_threshold: float | None,
    ) -> bool:
        if system_name == "always_pqc":
            return True
        if system_name == "always_aes":
            return False
        if system_name == "fixed_interval":
            if fixed_interval_k is None:
                raise ValueError("fixed_interval_k is required for fixed_interval mode")
            return (int(transmission["tx_id"]) + 1) % fixed_interval_k == 0
        if system_name == "anomaly_only":
            if anomaly_threshold is None:
                raise ValueError("anomaly_threshold is required for anomaly_only mode")
            return float(transmission["A_i"]) > anomaly_threshold
        if system_name == "proposed":
            return self.trust_score < self.tau
        raise ValueError(f"Unknown system name: {system_name}")
