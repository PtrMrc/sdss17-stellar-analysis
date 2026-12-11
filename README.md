# SDSS17 Stellar Classification & Redshift Analysis

*[Magyar összefoglaló lentebb](#magyar-összefoglaló)*

A university statistical analysis and machine learning project exploring astronomical observations from the Sloan Digital Sky Survey (DR17). Using only five photometric filter magnitudes (`u, g, r, i, z`) and four derived color indices (`u−g, g−r, r−i, i−z`) on a clean stratified sample (`12,000` train / `3,000` test, without telescope metadata), the project evaluates how well inexpensive photometry can approximate expensive spectroscopic measurements (`redshift` and `class`).

## Methods

1. **Hypothesis Testing:** Shapiro–Wilk normality check followed by a two-sided Mann–Whitney U test comparing `GALAXY` and `QSO` redshift distributions.
2. **Regression (`redshift`):** Ridge Regression vs. Random Forest Regressor (with a `DummyRegressor` baseline and 5-fold CV).
3. **Classification (`STAR` / `GALAXY` / `QSO`):** Linear Discriminant Analysis (LDA) vs. Multilayer Perceptron (`MLPClassifier`, with a `DummyClassifier` baseline and 5-fold stratified CV).

## Key Results

Nonlinear models consistently outperformed linear baselines in both tasks, matching the curved class boundaries revealed by derived color indices:

| Task | Comparison | Main Finding (Test Set / Training Hypothesis Test) |
|---|---|---|
| **Hypothesis Testing** | `GALAXY` vs. `QSO` (`redshift`) | Significant difference ($p < 0.001$): quasars have a much higher median redshift (`1.666` vs. `0.445`; `95.3%` probability superiority). |
| **Regression (`redshift`)** | `Ridge` vs. `Random Forest` | Random Forest reaches `R² = 0.465`, `MAE = 0.254` (vs. Ridge `R² = 0.289`, `MAE = 0.372`); galaxy redshift is predicted accurately (`MAE = 0.095`). |
| **Classification (`3 classes`)** | `LDA` vs. `MLP` | MLP achieves `87.2%` accuracy, `83.4%` balanced accuracy, and `0.956` OvR ROC-AUC (vs. LDA `67.1%` balanced accuracy), lifting `STAR` recall from `31.3%` to `76.2%`. |

![Raw photometry vs. derived color indices](figures/eda_color_color.png)
*Derived color indices (`g − r` vs. `u − g`, right) separate quasars, stars, and galaxies far better than raw magnitudes (`g` vs. `u`, left), while revealing curved class boundaries.*

![Confusion matrices for LDA and MLP](figures/classification_confusion_matrices.png)
*Linear LDA misses most stars (`31.3%` recall) because they lie in a curved band between quasars and galaxies; nonlinear MLP recovers them cleanly (`76.2%` recall).*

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

Egyetemi statisztikai és gépi tanulási projekt a Sloan Digital Sky Survey (DR17) égitest-adataira építve. A vizsgálat azt elemzi, mennyire becsülhető pusztán az öt olcsó fotometriai színszűrő (`u, g, r, i, z`) és a belőlük számított négy színindex alapján a vöröseltolódás (`redshift`), valamint a három égitest-osztály (`STAR`, `GALAXY`, `QSO`). A Mann–Whitney-próba alapján a kvazárok vöröseltolódása szignifikánsan nagyobb a galaxisokénál (`p < 0,001`, 95,3%-os valószínűségi fölény), mind a regresszióban (`Random Forest`: `R² = 0,465`, galaxisokon `MAE = 0,095` vs. `Ridge`: `R² = 0,289`), mind az osztályozásban (`MLP`: 87,2% pontosság, 83,4% kiegyensúlyozott pontosság, `0,956` OvR AUC vs. `LDA`: 67,1% kiegyensúlyozott pontosság) pedig a nemlineáris modellek nyújtottak lényegesen jobb teljesítményt. A teljes folyamat a `projekt.ipynb` fájlban követhető végig.

---

*Debreceni Egyetem (University of Debrecen) — Mesterséges intelligencia módszerek statisztikai analízise, 2026 őszi félév (Fall 2026).*
