# HW3: MLP vs CNN on CIFAR-10

Machine Learning & Neural Networks for Neuroscience, Bar-Ilan University.
Daniil Miloserdov and Nandana Dileep.

The report is in [`report/HW3_report.pdf`](report/HW3_report.pdf).

## What is where

| file / folder | what it is |
|---|---|
| `common.py` | shared code: data loading, training loop, overfitting rules, plots, all the models |
| `task1_mlp_vs_cnn.py` | task 1: MLP vs CNN, hyperparameter search with 3-fold CV, weights and feature maps |
| `task2_overfitting.py` | task 2: small vs large CNN, when overfitting starts, dropout vs weight decay |
| `task3_augmentation.py` | task 3: augmentations, CNN with and without them, every augmentation alone |
| `task4_hybrid.py` | task 4 (creativity): hybrid CNN + MLP-Mixer |
| `bonus_heatmaps.py` | extra: Grad-CAM / SmoothGrad heatmaps and the CNN's most confident mistakes |
| `replot_figures.py` | redraws the bar charts and task 2 figures from `results/` without training |
| `HW3_kaggle.ipynb` | the notebook we ran on Kaggle; it writes all the scripts above with `%%writefile` and runs them |
| `figures/` | all figures from our run |
| `results/` | tables (`.csv`, `.md`) and training histories (`.json`) from our run |
| `logs/` | full console output of every script |
| `report/` | the report (`.tex` + `.pdf`); it takes its figures from `figures/`, only the architecture drawing is in `report/figures/` |

All numbers in the report come from the run that is saved here (Kaggle, one Tesla T4).

## How to run

Needs a GPU. Task 1 has to run first, tasks 2-4 take the best configs from `results/task1_summary.json`.

```
python task1_mlp_vs_cnn.py      # ~1 h 10 min on a T4
python task2_overfitting.py     # ~55 min
python task3_augmentation.py    # ~40 min
python task4_hybrid.py          # ~16 min
python bonus_heatmaps.py        # ~12 min, optional
```

Or on Kaggle: import `HW3_kaggle.ipynb`, turn on GPU T4 and Internet, Run All.

CIFAR-10 is downloaded automatically into `data/` (or taken from `/kaggle/input` if it is added there).

Options:
- `--fake`: tiny random data, just to check that everything runs
- `--epochs N`: fewer or more epochs
- task 1: `--skip_cv` reuses the saved CV results, `--cnn_weight_decay 5e-4` adds weight decay to the final CNN
- task 3: `--no_ablation`: only with/without augmentation (2 trainings instead of 8)

GPU training is not bit-exact, so a rerun gives slightly different numbers (about 1 pp).
