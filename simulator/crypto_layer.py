from __future__ import annotations

from dataclasses import dataclass

from config import AES_TOTAL_MS, E_AES_UJ, E_HMAC_UJ, E_MLKEM_UJ, HMAC_SHA256_MS, MLKEM_TOTAL_MS


@dataclass(frozen=True)
class CryptoProfile:
    aes_energy_uj: float
    hmac_energy_uj: float
    pqc_energy_uj: float
    total_energy_uj: float
    total_time_ms: float


def energy_cost(mode: str) -> float:
    if mode == "aes":
        return E_AES_UJ
    if mode == "hmac":
        return E_HMAC_UJ
    if mode == "pqc":
        return E_MLKEM_UJ
    if mode == "lightweight":
        return E_AES_UJ + E_HMAC_UJ
    raise ValueError(f"Unsupported crypto mode: {mode}")


def transaction_profile(system_name: str, pqc_triggered: bool) -> CryptoProfile:
    if system_name == "always_pqc":
        return CryptoProfile(
            aes_energy_uj=0.0,
            hmac_energy_uj=0.0,
            pqc_energy_uj=E_MLKEM_UJ,
            total_energy_uj=E_MLKEM_UJ,
            total_time_ms=MLKEM_TOTAL_MS,
        )

    aes_energy = E_AES_UJ
    hmac_energy = E_HMAC_UJ
    pqc_energy = E_MLKEM_UJ if pqc_triggered else 0.0
    total_time_ms = AES_TOTAL_MS + HMAC_SHA256_MS + (MLKEM_TOTAL_MS if pqc_triggered else 0.0)
    return CryptoProfile(
        aes_energy_uj=aes_energy,
        hmac_energy_uj=hmac_energy,
        pqc_energy_uj=pqc_energy,
        total_energy_uj=aes_energy + hmac_energy + pqc_energy,
        total_time_ms=total_time_ms,
    )
