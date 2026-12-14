# Used Mobile and Tablet Price Prediction

Predicting the price of used phones and tablets with **linear regression**: data cleaning, exploratory analysis, outlier handling, scaling and encoding, then a comparison of four preprocessing variants.

## Dataset

`input_data/used_device_data.csv`: 3,454 devices and 14 columns.

| Type | Columns |
|---|---|
| Target | `normalized_used_price` |
| Numeric | `screen_size`, `rear_camera_mp`, `front_camera_mp`, `internal_memory`, `ram`, `battery`, `weight`, `days_used`, `normalized_new_price` |
| Categorical | `device_brand`, `os`, `internet` (4G / 5G), `release_year` |

## Workflow (`Predict_Mobile_Price.ipynb`)

1. **Cleaning:** no duplicates; missing values filled with the mode (cameras, memory) or the median (RAM, battery, weight); `release_year` treated as a category.
2. **Univariate analysis:** distribution, skew and outliers of every numeric variable; frequency of every category; rare brands grouped into one `Rare` class (threshold 29).
3. **Bivariate analysis:** correlation of numeric inputs with the price, chi-square tests between categorical inputs, and the price compared across brand, OS, release year and network.
4. **Outliers, two cases:** keep all outliers and scale with `RobustScaler`, or remove outliers across all numeric variables and scale with `MinMaxScaler`.
5. **Encoding:** label encoding for `release_year`, one-hot encoding for brand, OS and network.
6. **Modelling:** `LinearRegression`, each case with and without scaling, scored by R² and RMSE.

## Results

| Outliers removed | Scaled | R² train | RMSE train | R² test | RMSE test |
|---|---|---|---|---|---|
| Yes | Yes | 0.863 | 0.216 | 0.822 | 0.238 |
| No | Yes | 0.867 | 0.217 | 0.832 | 0.240 |
| Yes | No | 0.863 | 0.216 | 0.822 | 0.238 |
| No | No | 0.867 | 0.217 | 0.832 | 0.240 |

- Scaling does not change the results, which is expected: scaling inputs does not change the predictions of ordinary linear regression.
- Removing outliers gives a slightly lower R² but also a slightly lower RMSE, and it discards part of the data.
- The target is a normalized price, so RMSE is on that scale and not in currency.

## Limitations and next steps

- The split uses `train_test_split(..., train_size=0.2)`, so the model learns from **20%** of the data and is tested on 80%. An 80/20 split (`test_size=0.2`) and cross-validation would likely give more reliable and better results.
- Only linear regression is used. Regularised models (Ridge, Lasso) and tree-based models are natural comparisons.
- Residual analysis and a check of the linear-regression assumptions are not included yet.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy jupyter
jupyter notebook Predict_Mobile_Price.ipynb
```

The notebook imports two helper modules, `analysis/analyzer.py` (`TTTH_Analyzer`, plotting and statistical tests) and `processor/feature.py` (`FeatureProcessor`, missing values and rare categories). Keep both folders next to the notebook.

## Files

```
Predict_Mobile_Price.ipynb
input_data/used_device_data.csv
analysis/analyzer.py
processor/feature.py
README.md
```
