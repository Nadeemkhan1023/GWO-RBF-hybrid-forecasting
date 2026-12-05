# Code and results: GWO-optimised RBF learning for overloaded sensor uplinks and hybrid solar-wind forecasting

Companion deposit of the article by K. T. Tasneem, S. A. J. Francis and N. A. Khan (Scientific Reports, revision 1).
Repository: https://github.com/Nadeemkhan1023/GWO-RBF-hybrid-forecasting. Licence: MIT (code); generated results CC BY 4.0.

## Data (not redistributed; download and place as below, paths set at the top of `data.py`)
* Solar Power Generation Data (A. Kannal, Kaggle, 2020): https://www.kaggle.com/datasets/anikannal/solar-power-generation-data
  -> SOLAR folder: `Plant_1_Generation_Data.csv`, `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`, `Plant_2_Weather_Sensor_Data.csv`
* Wind Turbine Scada Dataset (B. Erisen, Kaggle, 2019): https://www.kaggle.com/datasets/berkerisen/wind-turbine-scada-dataset -> WIND path: `T1.csv`

## Environment
Python 3.12.10, NumPy 2.5.4 (OpenBLAS 0.3.34), pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0,
PyTorch 2.14.1 (CPU, oneMKL 2026.1), matplotlib 3.11.2. All experiments ran single-threaded on an AMD Ryzen 5 7530U, 16 GB RAM, Windows 11.

## Modules
`data.py` (pre-processing, constructed hybrid, alignment, features) · `rbfnn.py` (RBF network) · `metaheuristics.py` (GWO, PSO, WOA,
random search, I-GWO, Bayesian optimisation) · `baselines.py` · `comms.py` (overloaded MIMO uplink, detectors, CC/NC-HARQ, channel
models, overhearing) · `metrics.py` (metrics, Diebold-Mariano test).

## Reproducing the paper (run from `code/`)
| Output | Command |
|---|---|
| Table 2, Fig. 3, Tables S1, S3 | `python forecast_experiments.py` (all three data sets; `--datasets HYB-P2` for the main one only) |
| Fig. 4a-e, Tables S2, S4 | `python comms_experiments.py` |
| Fig. 5a-c | `python e2e_experiments.py` |
| Tables S5-S8, S15, Fig. 3d | `python rev1_analysis.py` |
| Tables S14, S16a, S17a, S18a, Fig. 4f,g | `python rev1_link_experiments.py --parts chan oh decomp pilots tune` |
| Tables S9, S11, S12, S20, S21, Fig. 6c,d | `python rev1_forecast_experiments.py --parts opt3 tuned lc roll alt` |
| Tables S16b, S17b, S18b, S19, Fig. 5d | `python rev1_e2e_experiments.py --parts aware decomp oh chan` |
| Table S10 | `python rev1_complexity.py` |
| Figures | `python figures.py; python figures_rev1.py` |
| Supplementary Information | `python build_supplementary_rev1.py` |

Every experiment checkpoints each run, so interrupted jobs resume. `results/` holds all generated outputs; `results/runs/` holds
per-run checkpoints including test-set predictions (used for the statistical tests).
