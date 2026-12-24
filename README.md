# OTAIDM

**A Hierarchical Machine Learning Framework for Preoperative Risk Stratification of Ovarian Tumors**

## 1. Overview

This repository contains the source code and trained models for the Ovarian Tumor Artificial Intelligence Diagnostic Model (OTAIDM), a hierarchical machine learning framework developed for preoperative risk stratification of ovarian tumors.

OTAIDM consists of two models:

- **Primary Model:** Distinguishes benign ovarian masses (BOM) from non-benign ovarian tumors (NBOT), where NBOT includes borderline ovarian tumors (BOT) and malignant ovarian tumors (MOT).
- **Secondary Model:** Distinguishes BOT from early-stage MOT (FIGO stages I–II) among patients in the intermediate-risk group identified by the Primary Model.

## 2. Repository Contents

| File | Description |
|---|---|
| `OTAIDM.ipynb` | Main Jupyter Notebook for model development and analysis |
| `utils_data_preparation.py` | Data preprocessing and imputation functions |
| `utils_data_preparation_2.py` | Additional data preparation functions |
| `plots_model_asstes.py` | Plotting and visualization functions |
| `features_auc.json` | Primary Model feature configuration |
| `Secondary Model_features.json` | Secondary Model feature configuration |
| `rf_model_NBOT_BOM.pkl` | Trained Primary Model |
| `Secondary Model.pkl` | Trained Secondary Model |
| `requirements.txt` | Python package dependencies |

## 3. Software Requirements

- Python 3.11

Install the required packages using:

```bash
pip install -r requirements.txt
```

## 4. Running the Code

1. Clone or download this repository.
2. Install the required Python packages.
3. Place the required input data in the directory specified by the Notebook.
4. Open `OTAIDM.ipynb` using Jupyter Notebook or JupyterLab.
5. Update the local data and output paths as needed before execution.

The patient-level datasets used in this study are not publicly available because they contain identifiable patient information and are subject to institutional review board restrictions. 

## 5. Terminology Mapping

To keep the code reproducible without altering the original pipeline, some 
internal identifiers and intermediate outputs retain legacy names. Please use 
the mapping below when comparing code outputs with the manuscript:

| Code / intermediate output | Manuscript terminology |
|----------------------------|------------------------|
| `Benign`                   | BOM (Benign ovarian mass) |
| `Malignant`                | NBOT (Non-benign ovarian tumor) |
| `Borderline`               | BOT (Borderline ovarian tumor) |
| `Eval`                     | Validation |
| `Train+Eval`               | Train + Validation (if applicable) |

Note: Internal variable names, file names, and intermediate column names are 
kept unchanged to avoid breaking the analysis pipeline. Final figures in the 
manuscript have been updated to the terminology above.

## 6. Data Availability

The datasets analysed during this study are not publicly available because they contain identifiable patient information and are subject to institutional review board restrictions, but are available from the corresponding author on reasonable request.

## 7. Model Availability

The trained model files are provided in this repository, subject to the availability and size limitations of GitHub.

## 8. Citation

If you use this code or model, please cite the corresponding publication:

[Add the full reference after publication.]

## 9. Contact

For questions about the code or data access, please contact the corresponding author.
