# SDSS17 Stellar Classification & Redshift Analysis

*[Magyar összefoglaló lentebb](#magyar-összefoglaló)*

A university statistical analysis and machine learning project exploring astronomical observations from the Sloan Digital Sky Survey (DR17). Using only photometric filter magnitudes (`u, g, r, i, z`) and derived color indices, the goal is to compare redshift distributions, estimate continuous `redshift`, and classify celestial objects (`STAR`, `GALAXY`, `QSO`).

## Methods

1. **Hypothesis Testing:** Shapiro–Wilk normality check followed by a two-sided Mann–Whitney U test comparing `GALAXY` and `QSO` redshift distributions.
2. **Regression (`redshift`):** Ridge Regression vs. Random Forest Regressor (with a `DummyRegressor` baseline and 5-fold CV).
3. **Classification (`STAR` / `GALAXY` / `QSO`):** Linear Discriminant Analysis (LDA) vs. Multilayer Perceptron (`MLPClassifier`, with a `DummyClassifier` baseline and 5-fold CV).

## Project Structure

```text
sdss17-stellar-analysis/
├── data/                # star_classification.csv (ignored by git)
├── figures/             # exported plots
├── src/
│   ├── __init__.py
│   └── utils.py         # helper functions for metrics and plots
├── projekt.ipynb        # main analysis, statistics and interpretation
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup & Data

1. Create a virtual environment and install dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Download the dataset into `data/star_classification.csv` (Sloan Digital Sky Survey DR17; Kaggle: `fedesoriano/stellar-classification-dataset-sdss17`, mirrored on Hugging Face: `idoyaaran/stellar-classification-eda`):

   ```powershell
   Invoke-WebRequest -Uri "https://huggingface.co/datasets/idoyaaran/stellar-classification-eda/resolve/main/star_classification.csv" -OutFile "data/star_classification.csv"
   ```

3. Open and run `projekt.ipynb` to reproduce the full analysis.

---

## Magyar összefoglaló

Egyetemi statisztikai és gépi tanulási projekt a Sloan Digital Sky Survey (DR17) égitest-adataira építve. A vizsgálat azt elemzi, mennyire becsülhető pusztán az öt fotometriai színszűrő (`u, g, r, i, z`) és a belőlük számított színindexek alapján a vöröseltolódás (`redshift`), valamint a három égitest-osztály (`STAR`, `GALAXY`, `QSO`). Az elemzés öt módszerre épül: egy hipotézisvizsgálatra (Shapiro–Wilk + kétoldali Mann–Whitney-próba), két regressziós modellre (Ridge vs. Random Forest) és két osztályozóra (LDA vs. MLP), a teljes folyamat a `projekt.ipynb` fájlban követhető végig.

---

*Debreceni Egyetem (University of Debrecen) — Mesterséges intelligencia módszerek statisztikai analízise, 2026 őszi félév (Fall 2026).*
