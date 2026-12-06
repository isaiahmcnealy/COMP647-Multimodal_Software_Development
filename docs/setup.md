# Project Setup

## Shared Drive

Large files (data, features, results, checkpoints and figures) live in the shared drive, not github.

| Folder  | Contents  |
|---|---|
| `raw/`  | Dataset files as downloaded eg json splits, zips  |
| `featues/<encoder>/`  | Cached encoder outputs, e.g. `features/resnet50/train.pt` |
| `checkpoints/<model>/`  | Model weights |
| `results/<model>/`  | Metrics, predictions, training history  |
| `figures/<model>/`  | Plots for the reports  |


## Path Constants

These are defined in Setup 2 of the 00_template.ipynb. Do not edit them, instead add your own subfolders in your own cells.


| Constant  | Path  |
|---|---|
| `DRIVE_ROOT`  | `/content/drive/Shareddrives/Multimodal Software Development. COMP 647` |
| `RAW_DIR`, `FEATURES_DIR`, `RESULTS_DIR`, `CHECKPOINTS_DIR`, `FIGURES_DIR` | `DRIVE_ROOT/<folder>` |
| `LOCAL_DATA_DIR`  | `/content/data`, Google Colab's local disk |
| `REPO_DIR`  | `/content/COMP647-Multimodal_Software_Development`, Github repo |


## Starting a Notebook

1. Open the template 00_template.ipynb in Colab
  https://github.com/isaiahmcnealy/COMP647-Multimodal_Software_Development/blob/setup_main/notebooks/00_template.ipynb
2. Save a renamed copy in Google Drive (eg. 02_question_encoder.ipynb).
3. Change the runtime to T4 GPU.
4. Set `MODEL_NAME` in setup 2, then run all the setup cells.

A successful run prints the GPU name and shows `src` loaded from the repo.
You can refer to the sample outputs in the template.


## Saving work

Colab (free tier) can disconnect, so save to the Drive as you go. To enable this, refer to the Setup 7 helper functions:
- Results (metrics, history etc): `save_results`, `load_results`, `load_or_run`
- Weights and features: `save_tensors`, `load_tensors`.

Only cache the features from frozen encoders in eval mode, keeping the spatial tokens.


## Dependencies

Versions are pinned in `requirements.txt` to Colab's preinstalled versions, keeping installs fast and consistent.
To add a package, pin its version and include it in your pull request
