# MLP comparison

This folder compares the SmartIndoor final model (an RBF SVM on 200 selected access points) with fully connected neural networks (MLPs) with 3, 4 and 5 hidden layers, built in PyTorch. Both are tested on the UJIIndoorLoc dataset under the same rules: the same data cleaning, the same 13 building-and-floor classes, the same 5 folds grouped by person, and one final run on the official test file.

## Files

| File | What it is |
| :--- | :--- |
| `SmartIndoor_vs_MLP_Final.ipynb` | **Main notebook.** Runs everything from start to finish without any input: downloads the data, rebuilds the SmartIndoor pipeline (Part A), trains the MLPs (Part B), compares them (Part C) and summarises the results (Part D). |
| `SmartIndoor_MLP_comparison.ipynb` | Earlier version of the comparison notebook (MLP part only). Kept for reference. |
| `chosen_settings.csv` | Earlier version: dropout chosen for each MLP depth. |
| `mlp_cv_folds.csv` | Earlier version: score of every MLP setting on every fold. |
| `cv_comparison.csv`, `cv_comparison.png` | Earlier version: cross-validation comparison of the SVM, 1-NN and MLPs. |
| `test_comparison.csv` | Earlier version: results on the official test file. |
| `test_mlp_single_seeds.csv` | Earlier version: MLP test results averaged over 5 random seeds. |

The files marked "earlier version" come from the first notebook, in which the SVM was retrained without SmartIndoor's calibration step (about 90.1% instead of 90.55%). Use the main notebook for the final numbers.

## How to run

Open `SmartIndoor_vs_MLP_Final.ipynb` in Google Colab (preferably with a GPU: *Runtime → Change runtime type → T4 GPU*) or Jupyter, and choose **Run all**. It installs what it needs and takes about 15 to 40 minutes. All tables and figures are also saved to a `results/` folder.

## Main results (official test file, 1,111 scans)

| Method | Accuracy | Macro F1 |
| :--- | :---: | :---: |
| SmartIndoor SVM | 90.55% | 0.887 |
| 1-nearest neighbour (dataset paper) | 90.91% | 0.894 |
| MLP, 3 hidden layers (mean of 5 seeds) | 92.57% | 0.909 |
| MLP, 4 hidden layers (mean of 5 seeds) | 92.58% | 0.911 |
| MLP, 5 hidden layers (mean of 5 seeds) | 93.03% | 0.913 |

All 15 networks scored above the SVM, and McNemar's test shows the difference is significant for every depth (p ≤ 0.0055).
