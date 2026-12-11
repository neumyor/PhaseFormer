# PhaseFormer: From Patches to Phases for Efficient and Effective Time Series Forecasting

This repository implements the core methods of the paper **“PhaseFormer: From Patches to Phases for Efficient and Effective Time Series Forecasting”**, built with PyTorch Lightning for training and evaluation.

Compared with traditional patch/segment-based paradigms, PhaseFormer models in the **phase domain**:

- Splits time series into fixed cycles `period_len` and encodes them into *phase tokens*.
- Interacts in the phase space through a **cross-phase routing** mechanism.
- Stacks **phase blocks** layer by layer to predict future phases and reconstruct them back into time series.

---

## 🛠 Installation & Environment

- Python ≥ 3.9  
- PyTorch ≥ 2.1 (GPU acceleration recommended)  
- PyTorch Lightning ≥ 2.1  
- Other dependencies: `pandas`, `numpy`, `scikit-learn`, `easydict`

Install via pip:

```bash
pip install torch pytorch-lightning pandas numpy scikit-learn easydict
```

---

## 📂 Data Preparation

Place datasets under `resources/all_datasets/` in the following subdirectories (empty folders are already included for guidance):

- `ETT-small/`: `ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `ETTm2.csv`
- `electricity/`: `electricity.csv`
- `traffic/`: `traffic.csv`
- `weather/`: `weather.csv`

Dataset paths are centrally managed in `src/dataset/data_info.py`. For example:

```python
"ETTh1": {
    "data": "ett_h",
    "data_path": "ETTh1.csv",
    "batch_size": 256,
    "root_path": "./resources/all_datasets/ETT-small",
    "num_variants": 7,
}
```

You can override the default paths or batch sizes directly in the run scripts if needed.

---

## 🚀 Quick Start

This repository provides ready-to-run scripts with recommended hyperparameters for each dataset.
Make sure the corresponding data is available before running.

- **Run ETTh1:**

```bash
python run_etth1.py
```

This will train and evaluate on `pred_len ∈ {96, 192, 336, 720}` and export logs & test results to `./log/training_results/PhaseFormer/`.

- **Run Electricity:**

```bash
python run_electricity.py
```

It will run on the four forecast horizons and export a result summary CSV.

To adapt to other datasets, you can create similar `run_*.py` scripts by following these examples.

---

## 📊 Results & Logs

- Training progress and per-epoch evaluation metrics (MAE/MSE) are logged by Lightning’s `CSVLogger`:
  - Location: `./log/training_results/PhaseFormer/<dataset-lookback-horizon-...>/`
- After completion, summary CSV files are generated:
  - ETTh1: `summary_etth1_*.csv`
  - Electricity: `summary_electricity_*.csv`

---

## PhaseFormer+

PhaseFormer+ (`src/models/PhaseFormerPlus.py`) adds a trend pathway and gated level/shape fusion to PhaseFormer. `config/phaseformer_plus.py` holds the configurations of the main results (input length 720, nine datasets, horizons 96/192/336/720, seeds 2021-2023), layered as defaults, dataset-level and horizon-level settings.

Datasets additionally used: `solar/Solar.csv` and `m_dense/m_dense.csv` under `resources/all_datasets/`.

```bash
python run_phaseformer_plus.py --dataset ETTh1 --horizon 96 --seed 2021
python run_phaseformer_plus.py --all
python run_phaseformer_plus.py --summary
```

Results are written to `./log/phaseformer_plus/`. The reported numbers were produced with `torch==2.6.0` and `pytorch-lightning==2.6.5`.

---

## 🔑 Key Information for Reproducibility

- **Device:** Default `devices=[0]` (single GPU). Modify the Trainer config for multi-GPU or CPU.
- **Default window:** `seq_len=720`, `period_len=24` (customizable in run scripts).
- **Metrics:** MSE / MAE / RMSE / MAPE (see `src/utils/metrics.py`).
