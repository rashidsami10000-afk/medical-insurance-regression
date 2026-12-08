# Dataset — Medical Cost Personal Dataset

`insurance.csv` contains annual medical insurance charges for 1,338 individuals along with demographic and lifestyle attributes.

## Columns

| Column | Description |
|---|---|
| `age` | Age of the primary beneficiary |
| `sex` | `female` / `male` |
| `bmi` | Body mass index |
| `children` | Number of dependents covered |
| `smoker` | `yes` / `no` |
| `region` | Residential region (`northeast`, `northwest`, `southeast`, `southwest`) |
| `charges` | Annual medical cost (USD) — **target** |

## Source & Attribution

- Original dataset by **Brett Lantz**, published with *Machine Learning with R*.
- Widely mirrored on Kaggle as the **Medical Cost Personal Dataset**:
  <https://www.kaggle.com/datasets/mirichoi0218/insurance>
- This project uses the copy from the `stedy/Machine-Learning-with-R-datasets` repository.

## Notes

- The raw file has **1,338 rows** and **no missing values**.
- It contains **1 exact duplicate row** (a 19-year-old male, BMI 30.59, non-smoker, northwest, charges 1639.5631). The notebook removes it, leaving **1,337 rows** for modeling.
- The dataset is observational and US-specific. It is suitable for learning and portfolio work, not for real pricing decisions.

Please retain this attribution if you reuse the data.
