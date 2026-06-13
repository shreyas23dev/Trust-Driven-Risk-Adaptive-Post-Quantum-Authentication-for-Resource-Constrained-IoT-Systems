# Trust-Driven Risk-Adaptive PQC for IoT

This project builds a publication-oriented Python simulation for trust-based adaptive post-quantum authentication on resource-constrained IoT nodes. It models AES + HMAC as the lightweight default path, escalates to ML-KEM-512 when risk increases, compares against required baselines, and generates paper-ready tables and figures.

## Hardware baseline

- ARM Cortex-M4 @ 168 MHz (`STM32F407`)
- ML-KEM-512 total execution time: `5.20 ms`
- AES-128-CBC execution time: `0.10 ms`
- Device active power: `97.0 mW`
- Energy per ML-KEM operation: `0.5044 µJ`
- Energy per AES operation: `0.0097 µJ`

## Repository layout

- `config.py` — all simulation constants and hardware parameters
- `simulator/device.py` — per-device trust model and trigger logic
- `simulator/trust_engine.py` — trust computation and smoothing
- `simulator/crypto_layer.py` — energy accounting for AES, HMAC, and ML-KEM
- `simulator/attack_injector.py` — N-BaIoT loading plus synthetic fallback
- `simulator/gateway.py` — experiment orchestration, metrics, figures, tables
- `experiments/` — runnable experiment entrypoints
- `figures/` — generated plots in both `pdf` and `png`
- `results/` — generated tables in `csv` and `tex`

## Dataset instructions

Primary dataset: `N-BaIoT (Network Behavior of IoT)`

- Source: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/detection_of_IoT_botnet_attacks_N_BaIoT)
- Mirror: [Kaggle](https://www.kaggle.com/datasets/mkashifn/nbaiot-dataset)
- Place the dataset under `data/N-BaIoT/`
- Use any three device folders with benign and attack CSV files

Expected folder pattern:

```text
data/N-BaIoT/
  DeviceA/
    benign/
      *.csv
    attack/
      *.csv
  DeviceB/
  DeviceC/
```

If the dataset is missing, the code automatically falls back to `generate_synthetic_traffic()` and keeps that path explicitly labeled as synthetic.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python experiments/run_main_experiment.py
python experiments/run_sensitivity_threshold.py
python experiments/run_weight_sensitivity.py
python experiments/run_lambda_sensitivity.py
python experiments/run_baseline_comparison.py
```

## Output

Main outputs:

- `results/main_results_table.csv`
- `results/main_results_table.tex`
- `figures/fig1_energy_comparison.pdf` through `figures/fig10_energy_breakdown.pdf`

Additional CSV summaries:

- `results/threshold_sensitivity.csv`
- `results/weight_lambda_sensitivity.csv`
- `results/lambda_sensitivity.csv`
- `results/tradeoff_points.csv`
- `results/baseline_comparison.csv`

## Notes

- Weight sensitivity tests cover all required `(α, β, γ)` combinations.
- Lambda sensitivity tests cover all required `λ` values.
- Threshold sweeps cover `τ = 0.40` to `0.80`.
- Baselines include always-on PQC, always-on AES, fixed-interval PQC, and anomaly-only triggering.
- Candidate fixed-interval and anomaly-only baseline settings are selected by maximizing `TPR - FPR`, then breaking ties with lower energy.
