# Code and data for

**Machine learning-assisted prediction of phase regions in ternary isothermal
sections: Cross-system performance and limitations**

Bingzhou Ouyang, Yinping Zeng, Xi Li, Yong Du

The package follows the workflow of the paper:

```
1_data_generation  ->  2_model_and_prediction  ->  3_error_analysis
```

## 1_data_generation

| sub-folder | contents |
|---|---|
| `dataset/` | `our.csv`: 13,260 compositions on the 800 K isothermal sections of the ten ternary systems of Fe-Co-Ni-Cr-Al (47 descriptors, phase-count labels, ternary-system tag); `chosen_validation_systems.json`: validation-system assignment used for the reported configurations; feature lists and distribution plots |
| `pipeline/` | scripts that drive the CALPHAD calculations: binary and ternary point generation, symmetry handling (`turn_symmetry.py`), OCR of the calculated tables, and the `SUPPLY/` temperature lists. These scripts automate a thermodynamics GUI through `pyautogui`, so they are Windows- and installation-specific |
| `reference_dataset_deffrennes/` | scripts, summary tables, composition distributions and the ten supplementary composition tables of Deffrennes et al. (Mater. Des. 215 (2022) 110497), used for the cross-dataset comparison in Fig. 11 |

## 2_model_and_prediction

| file / folder | contents |
|---|---|
| `BaseModel.py` | the DNN used throughout (48-64-128-64-3, ReLU) and the cross-system `Model` wrapper |
| `run_similarity_pairs.py` | cross-system leave-one-system-out training and prediction for all ordered system pairs and seeds |
| `run_within_system_split.py` | within-system 80/20 stratified split; `--test-or-not false` trains on all samples and encodes the whole training set |
| `hpo/` | Optuna hyperparameter search (`config.py`, `NetWorkModel.py`, `tuner.py`) |
| `A_simple_DNN/` | the unified training/prediction module: model definition, data handling, tuners, cross-validation and retraining (`Model.py`, `config.py`, `data.py`, `tuner.py`, `cv_tuner.py`, `a_simple_DNN.py`, `a_simple_DNN_cv_retrain.py`, `cv/`, `utilis/`) |
| `rf/` | random-forest runs and its Optuna tuner (`run_cross.py`, `run_dev.py`, `tuner_cv.py`, `use_handly_loop.py`) |

Each run writes `pred.csv`, `metrics.json`, `history.csv` and `embeddings.npz`
(the 64-D output of the last hidden layer).

## 3_error_analysis

| sub-folder | contents |
|---|---|
| `summary/` | aggregation of the per-run outputs and the confusion matrices behind Tables S1 and S2 |
| `embedding/` | embedding-space analyses (Fig. 7-9, Table 3): Gaussian-KDE overlap, density dominance, PCA projection, class margins |
| `neighbours/` | error-in-other-region, nearest-neighbour and own-region analyses |
| `consistency/` | within-/between-system representation consistency (Fig. 10-11) |
| `figures/` | bar charts and heat maps (Fig. 2-6) |

## Environment

Python 3.10, numpy, pandas, scipy, scikit-learn, matplotlib, torch,
python-docx, openpyxl, optuna.  Install with

```
pip install -r requirements.txt
```

## Run order

```
# 1) data generation (the curated dataset is already provided)
cd 1_data_generation/pipeline
python complete_binary_points.py          # GUI automation, see notes below

# 2) model construction and prediction
cd ../../2_model_and_prediction
python run_similarity_pairs.py --seeds 1                    # 10 x 9 ordered pairs
python run_within_system_split.py --test-or-not true        # within-system split
python run_within_system_split.py --test-or-not false       # full-set encoding

# 3) error analysis
cd ../3_error_analysis/summary
python summary_all_runs.py
python recompute_confusion.py

cd ../embedding
python validation_run_label_kde_overlap.py
python density_dominance.py
python plot_embedding_pca.py --chosen-only

cd ../neighbours
python error_in_other_region.py
python neighbour_stats.py
python compare_neighbour_stats.py
python own_region_error_neighbours.py

cd ../consistency
python probe_within_between_validation.py
python plot_combined_metrics.py

cd ../figures
python plot_all_phase_region_accuracy.py
python plot_cv_heatmap.py
```

## Notes

- Paths are relative to each script; `DATA` resolves to
  `../1_data_generation/dataset/our.csv` after the folder is in place (the
  scripts expect the dataset in a sibling `dataset/` folder; adjust the `DATA`
  constant if you move it).
- Intermediate result folders (`runs/`, `our_dnn_dev/`, `embedding_pca/`,
  `results/`) are created at run time and are not shipped.
- `2_model_and_prediction/A_simple_DNN` expects `from Model import UnifiedModel`
  and `from config import ...` inside that folder; run the scripts from there.
- `1_data_generation/pipeline` reproduces the CALPHAD acquisition; it needs the
  same thermodynamics software installation and screen layout as the authors'
  workstation.
- The combined `All_for_rf*.csv` files of the reference dataset are regenerated
  by `reference_dataset_deffrennes/dataset/整合文件.py`.
- Random seeds are 42, 43 and 44 throughout.
- The SHAP analysis (not part of the main conclusions) can be provided on
  request.
