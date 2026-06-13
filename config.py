from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
NBAIOT_DIR = DATA_DIR / "N-BaIoT"
FIGURES_DIR = BASE_DIR / "figures"
RESULTS_DIR = BASE_DIR / "results"

# ML-KEM-512 on ARM Cortex-M4 @ 168 MHz
# Source: Gregor Seiler et al., "CRYSTALS-Kyber" NIST submission;
#         Abdulrahman et al. "Faster Kyber and Dilithium on Cortex-M4" (TCHES 2022)
MLKEM_KEYGEN_MS = 1.65
MLKEM_ENCAPS_MS = 1.73
MLKEM_DECAPS_MS = 1.82
MLKEM_TOTAL_MS = MLKEM_KEYGEN_MS + MLKEM_ENCAPS_MS + MLKEM_DECAPS_MS

# AES-128-CBC on ARM Cortex-M4 (32-byte payload, hardware-accelerated)
# Source: STM32F4 HAL benchmarks; mbedTLS Cortex-M4 measurements
AES_ENCRYPT_MS = 0.052
AES_DECRYPT_MS = 0.048
AES_TOTAL_MS = AES_ENCRYPT_MS + AES_DECRYPT_MS

# Power consumption: STM32F407 in active crypto mode
# Source: STM32F407 datasheet Table 19, VDD=3.3V, f=168MHz, all peripherals active
DEVICE_POWER_MW = 97.0

E_AES_UJ = DEVICE_POWER_MW * AES_TOTAL_MS / 1000
E_MLKEM_UJ = DEVICE_POWER_MW * MLKEM_TOTAL_MS / 1000

# HMAC-SHA256 for message authentication (used in lightweight mode alongside AES)
# Source: mbedTLS Cortex-M4 benchmarks
HMAC_SHA256_MS = 0.18
E_HMAC_UJ = DEVICE_POWER_MW * HMAC_SHA256_MS / 1000

N_DEVICES = 50
TRANSMISSIONS_PER_DEVICE = 200
TOTAL_TRANSMISSIONS = N_DEVICES * TRANSMISSIONS_PER_DEVICE

ATTACK_PROBABILITY = 0.05
ATTACK_DURATION_TX = 10
ATTACK_S_DEGRADATION = 0.40
ATTACK_A_SPIKE = 0.20
ATTACK_C_SPIKE = 0.60

NORMAL_S_RANGE = (0.92, 1.00)
NORMAL_A_RANGE = (0.00, 0.35)
NORMAL_C_RANGE = (0.00, 0.05)

RANDOM_SEED = 42
SEED_RUNS = [42, 123, 456, 789, 1337]

WEIGHT_CONFIGS = [
    (0.33, 0.33, 0.34),
    (0.60, 0.20, 0.20),
    (0.20, 0.60, 0.20),
    (0.20, 0.20, 0.60),
    (0.50, 0.30, 0.20),
]
LAMBDA_VALUES = [0.1, 0.2, 0.3, 0.5, 0.7]
TAU_VALUES = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

DEFAULT_ALPHA = 0.50
DEFAULT_BETA = 0.30
DEFAULT_GAMMA = 0.20
DEFAULT_LAMBDA = 0.30
DEFAULT_TAU = 0.65

FIXED_INTERVAL_K_VALUES = [5, 10, 20, 26, 50]
ANOMALY_THRESHOLDS = [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70]

ATTACK_TYPES = [
    "mirai_ack",
    "mirai_scan",
    "mirai_udp",
    "bashlite_junk",
    "bashlite_combo",
]

REPRESENTATIVE_DEVICE_ID = 0

PLOT_STYLE = "seaborn-v0_8-paper"
PLOT_FONT_SIZE = 11
FIGURE_DPI = 300

RESULT_TABLE_COLUMNS = [
    "system",
    "tau",
    "alpha",
    "beta",
    "gamma",
    "lambda",
    "total_energy_uj",
    "energy_saving_pct",
    "security_qualified",
    "tpr",
    "fpr",
    "fnr",
    "detection_latency_tx",
    "pqc_invocation_rate",
]


def ensure_output_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    NBAIOT_DIR.mkdir(parents=True, exist_ok=True)
