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

Following Time-Series-Library, each dataset has one script in `scripts/long_term_forecast/PhaseFormer/` that gives the full hyperparameters of every horizon. Make sure the corresponding data is available before running.

```bash
# one dataset, horizons 96/192/336/720
bash scripts/long_term_forecast/PhaseFormer/ETTh1.sh
# all seven datasets, followed by the collected results
bash scripts/long_term_forecast/PhaseFormer/run_all.sh
# collected results of finished runs
python run_phaseformer.py --summary
```

A single setting can also be run directly, e.g. `python run_phaseformer.py --data ETTh1 --pred_len 96 ...`. `python run_phaseformer.py --help` lists every hyperparameter.

---

## 📊 Results & Logs

- Training progress and per-epoch evaluation metrics (MAE/MSE) are logged by Lightning’s `CSVLogger`:
  - Location: `./log/training_results/PhaseFormer/<dataset-lookback-horizon-...>/`
- The test MSE and MAE of every run are appended to `./log/training_results/PhaseFormer/summary.csv`.

---

## PhaseFormer+

PhaseFormer+ (`src/models/PhaseFormerPlus.py`) adds a trend pathway and gated level/shape fusion to PhaseFormer. The scripts in `scripts/long_term_forecast/PhaseFormerPlus/` reproduce the main results (input length 720, nine datasets, horizons 96/192/336/720, seeds 2021-2023). Each script covers one dataset and gives the full hyperparameters of every horizon.

Datasets additionally used: `solar/Solar.csv` and `m_dense/m_dense.csv` under `resources/all_datasets/`.

```bash
# one dataset, all horizons and seeds
bash scripts/long_term_forecast/PhaseFormerPlus/ETTh1.sh
# all nine datasets, followed by the averaged results
bash scripts/long_term_forecast/PhaseFormerPlus/run_all.sh
# averaged results of finished runs
python run_phaseformer_plus.py --summary
```

`python run_phaseformer_plus.py --help` lists every hyperparameter.

Results are written to `./log/phaseformer_plus/`. The reported numbers were produced with `torch==2.6.0` and `pytorch-lightning==2.6.5`.

---

## 🔑 Key Information for Reproducibility

- **Device:** Default `devices=[0]` (single GPU). Modify the Trainer config for multi-GPU or CPU.
- **Default window:** `seq_len=720`, `period_len=24` (set by `--seq_len` and `--period_len`).
- **Metrics:** MSE / MAE / RMSE / MAPE (see `src/utils/metrics.py`).
---

## 📖 Citation

If you find this repository useful, please cite our papers:

```bibtex
@inproceedings{niu2026phaseformer,
  title     = {{PhaseFormer}: From Patches to Phases for Efficient and Effective Time Series Forecasting},
  author    = {Niu, Yiming and Deng, Jinliang and Tong, Yongxin},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}

@article{niu2026phaseformerplus,
  title   = {{PhaseFormer+}: A Unified Phase-Aligned View of Periodicity and Trend for Efficient Time-Series Forecasting},
  author  = {Niu, Yiming and Deng, Jinliang and Guo, Jingcai and Wang, Hao and Zhu, Xiaofeng and Tong, Yongxin},
  journal = {arXiv preprint arXiv:2612.21699},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.21699}
}
```
