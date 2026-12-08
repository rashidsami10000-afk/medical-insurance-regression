# Medical Insurance Charges — Multiple Linear Regression

A supervised machine-learning project that predicts **annual medical insurance charges (USD)** from demographic and lifestyle characteristics, built with **Multiple Linear Regression**.

The workflow intentionally follows the classic regression-notebook structure — load → understand → clean → EDA → feature selection → split → train → interpret → predict → evaluate → residual analysis → conclusion — but adds the rigor expected in a portfolio piece: cross-validation, VIF/p-value checks, adjusted R², residual diagnostics, a saved reusable model, and a tuned Random Forest benchmark.

---

## Project Overview

- **Type:** Supervised Learning — Regression
- **Primary model:** Multiple Linear Regression (with one engineered interaction term)
- **Benchmark:** Tuned Random Forest (see [Random Forest Comparison](#random-forest-comparison))
- **Target:** `charges` — annual medical insurance cost (USD)
- **Dataset:** [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) (Brett Lantz, *Machine Learning with R*)
- **Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Scikit-learn, Joblib

---

## Dataset

`data/insurance.csv` — 1,338 rows × 7 columns (1 exact duplicate removed → **1,337 rows**).

| Column | Type | Description |
|---|---|---|
| `age` | numeric | Age of the primary beneficiary |
| `sex` | categorical | `female` / `male` |
| `bmi` | numeric | Body mass index |
| `children` | numeric | Number of dependents covered |
| `smoker` | categorical | `yes` / `no` |
| `region` | categorical | Residential region in the US |
| `charges` | numeric | **Target** — annual medical cost (USD) |

No missing values. The target is right-skewed (skewness ≈ 1.52), which shows up later in the residual diagnostics.

---

## Workflow

1. **Import libraries**
2. **Load the dataset**
3. **Understand the data** — types, nulls, duplicates, summary statistics
4. **Data cleaning** — remove the exact duplicate row
5. **EDA** — target distribution, numeric relationships, correlation heatmap, categorical boxplots, smoker × BMI interaction
6. **Feature selection & engineering** — numeric-only baseline, VIF, OLS p-values, interaction term
7. **Train-test split** — 80/20, `random_state=42`, split before any scaling
8. **Model training** — `Pipeline(StandardScaler + OneHotEncoder + LinearRegression)`
9. **Interpretation** — standardized and raw-scale coefficients
10. **Predictions** — actual vs predicted table
11. **Evaluation** — MAE, MSE, RMSE, R², adjusted R², MAPE, 5-fold CV
12. **Visualization** — actual vs predicted
13. **Residual analysis** — residual plot, histogram, Q-Q plot, Shapiro-Wilk
14. **Custom prediction & persistence** — save/reload with Joblib, predict new people
15. **Random Forest comparison** — default vs tuned RF against the linear baseline
16. **Conclusion**

---

## Key EDA Findings

- **Smoking dominates the target:** mean charges are **USD 32,050** for smokers vs **USD 8,441** for non-smokers.
- Numeric correlations with `charges` are modest: `age` 0.30, `bmi` 0.20, `children` 0.07.
- A numeric-only model (`age`, `bmi`, `children`) reaches only **R² ≈ 0.14** — categorical information is essential.
- The scatter plot of `charges` vs `bmi` colored by smoking status reveals **different slopes**: BMI matters far more for smokers. This motivates the `smoker × bmi` interaction.

![Charges vs BMI by smoking status](assets/smoker_bmi_interaction.png)

---

## Feature Selection & Engineering

| Column | Decision | Reason |
|---|---|---|
| `age` | ✅ Keep | Highly significant (p < 0.001); charges rise with age |
| `bmi` | ✅ Keep | Main effect required for the interaction; standalone effect negligible for non-smokers |
| `children` | ✅ Keep | Highly significant (p < 0.001); small positive effect |
| `smoker` | ✅ Keep | Dominant driver of charges |
| `smoker_bmi` | ✅ Keep (engineered) | Captures the interaction; the smoker penalty grows with BMI |
| `sex` | ❌ Drop | Not significant (p ≈ 0.698) |
| `region` | ❌ Drop | Small regional differences, but adds negligible CV performance |

**Numeric VIF:** age 1.014, bmi 1.012, children 1.002 → no meaningful multicollinearity.

**Interaction gain:**

| Model | Test R² | 5-fold CV R² |
|---|---|---|
| Without `smoker × bmi` | 0.8046 | 0.7260 |
| With `smoker × bmi` | **0.8834** | **0.8211** |

---

## Final Model

Raw-scale equation learned on the training set:

```
charges = -2367.66
        +  260.51 × age
        -    1.13 × bmi
        +  575.51 × children
        - 21412.83 × smoker
        +  1464.73 × (smoker × bmi)
```

where `smoker = 1` for smokers and `0` otherwise.

**Interpretation**

- **Age:** +USD 260.51 per additional year.
- **Children:** +USD 575.51 per additional dependent.
- **BMI (non-smokers):** ≈ 0 and not significant on its own.
- **Smoking:** the smoker term is negative, but the interaction is positive. The net smoker premium grows with BMI:
  - BMI 20 → ≈ +USD 7,882
  - BMI 30 → ≈ +USD 22,529
  - BMI 40 → ≈ +USD 37,176

In short: **smoking is expensive, and its cost rises sharply with BMI.**

---

## Model Performance

| Metric | Value |
|---|---|
| **Test R²** | **0.8834** |
| **Adjusted R²** | **0.8812** |
| **MAE** | **USD 2,828.54** |
| **MSE** | 21,429,918.47 |
| **RMSE** | **USD 4,629.25** |
| **MAPE** | 27.70% |
| **5-fold CV R²** | **0.8211 ± 0.0270** |

> The single 80/20 split is favorable (R² 0.883); 5-fold CV gives a more conservative **R² 0.821**. Quote the CV number when comparing models.

### Actual vs Predicted

![Actual vs predicted charges](assets/actual_vs_predicted.png)

### Residual Diagnostics

![Residual diagnostics](assets/residual_diagnostics.png)

The residuals fan out at higher predictions (**heteroscedasticity**) and fail the Shapiro-Wilk normality test (p ≈ 4×10⁻²²), mirroring the right-skewed target. These are documented limitations, not hidden failures.

---

## Random Forest Comparison

To test whether a non-linear model can beat the interpretable linear baseline, the notebook also benchmarks a **Random Forest** on the same split and features. Two versions are evaluated: an untuned 300-tree forest and a 5-fold `GridSearchCV`-tuned forest.

| Model | Test R² | MAE | RMSE | MAPE | 5-fold CV R² |
|---|---|---|---|---|---|
| Linear Regression | 0.8834 | USD 2,828.54 | USD 4,629.25 | **27.70%** | 0.8211 ± 0.0270 |
| Random Forest (default) | 0.8719 | USD 2,704.52 | USD 4,852.59 | 42.04% | 0.8132 ± 0.0085 |
| **Random Forest (tuned)** | **0.8978** | **USD 2,410.63** | **USD 4,333.05** | 31.07% | **0.8416 ± 0.0184** |

Best RF params: `max_depth=8`, `max_features=0.6`, `min_samples_leaf=4`, `n_estimators=300`.

**Key takeaways**
- The default RF **overfits** (train R² ≈ 0.974 vs CV R² ≈ 0.813) and is worse than linear on cross-validation.
- The tuned RF wins overall: **CV R² 0.8416 vs 0.8211**, test R² 0.8978 vs 0.8834, and lower MAE/RMSE.
- RF is much better for **smokers** (MAE USD 2,567 vs 4,753) and **high charges** (>USD 40k: 3,535 vs 5,713).
- Linear is slightly better for **non-smokers** (MAE USD 2,273 vs 2,365) and **low charges** (<USD 10k MAPE 36.84% vs 45.19%), which is why its overall MAPE is lower.
- RF importance is concentrated in smoking: `smoker_bmi` 56.9% + `smoker_yes` 24.3% ≈ **81%**.
- A raw-feature RF (without `smoker_bmi`) still reaches test R² **0.8924**, so the model learns the interaction on its own.

![Random Forest comparison](assets/model_comparison.png)

**Verdict:** keep the linear model as the interpretable baseline and the tuned RF as the accuracy benchmark.

---

## Project Structure

```
medical-insurance-regression/
├── Medical_Insurance_Regression.ipynb   # executed notebook with outputs
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── insurance.csv
│   └── README.md
├── models/
│   └── insurance_linear_regression.joblib
└── assets/
    ├── target_distribution.png
    ├── numeric_distributions.png
    ├── numeric_vs_target.png
    ├── heatmap.png
    ├── categorical_boxplots.png
    ├── smoker_bmi_interaction.png
    ├── model_comparison.png
    ├── actual_vs_predicted.png
    ├── residuals_vs_predicted.png
    └── residual_diagnostics.png
```

---

## How to Run

1. Clone or download the project:

   ```bash
   cd medical-insurance-regression
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Launch Jupyter:

   ```bash
   jupyter notebook
   ```

4. Open `Medical_Insurance_Regression.ipynb` and run all cells.

To generate a model and use it directly:

```python
import joblib
import pandas as pd

model = joblib.load("models/insurance_linear_regression.joblib")

person = pd.DataFrame([{
    "age": 45, "bmi": 35.0, "children": 2,
    "smoker": "yes", "smoker_bmi": 35.0,
}])
print(model.predict(person))
```

---

## Limitations

- Residuals are non-normal and heteroscedastic; the target is right-skewed.
- Linear regression cannot capture sharp thresholds (e.g., BMI categories) or unobserved factors such as genetics, provider, and plan type.
- A single train/test split is noisy; cross-validation is reported to compensate.
- The dataset is observational and US-specific; results may not generalize.

---

## Future Improvements

- Model `log(charges)` to reduce skew, then back-transform with a smearing correction.
- Add `smoker × age` or BMI binning.
- Try **Ridge/Lasso** to regularize and compare against OLS.
- Already benchmarked against Random Forest; next, try Gradient Boosting / XGBoost.
- Validate on an external insurance dataset.

---

## Tech Stack

- **Python** — Pandas, NumPy, SciPy
- **Visualization** — Matplotlib, Seaborn
- **Machine Learning** — Scikit-learn
- **Persistence** — Joblib

---

## License

Open source and available for learning and portfolio use. The dataset belongs to its original authors; see `data/README.md` for attribution.
