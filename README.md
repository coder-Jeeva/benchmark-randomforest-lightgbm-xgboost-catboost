# benchmark-randomforest-lightgbm-xgboost-catboost

A unified machine learning pipeline for comparing Random Forest, XGBoost, LightGBM, and CatBoost on a regression task. The notebook generates a synthetic dataset, performs train/test splitting and feature scaling, tunes each model with `GridSearchCV`, and compares the tuned models using RMSE and R² score.

## Models Compared

| Model | Tuned Parameters |
|---|---|
| Random Forest | `n_estimators`, `max_depth` |
| XGBoost | `n_estimators`, `learning_rate`, `max_depth` |
| LightGBM | `n_estimators`, `learning_rate`, `max_depth` |
| CatBoost | `iterations`, `learning_rate`, `depth` |

## Example Results

The following results were produced on a synthetic dataset with 1,000 samples and 10 features:

| Model | RMSE | R² Score | Best Parameters |
|---|---:|---:|---|
| CatBoost | 23.508057 | 0.967229 | `depth=4`, `iterations=100`, `learning_rate=0.1` |
| LightGBM | 32.761802 | 0.936351 | `learning_rate=0.1`, `max_depth=5`, `n_estimators=100` |
| XGBoost | 33.759551 | 0.932415 | `learning_rate=0.1`, `max_depth=3`, `n_estimators=100` |
| Random Forest | 51.701947 | 0.841484 | `max_depth=10`, `n_estimators=100` |

> CatBoost achieved the lowest RMSE and the highest R² score in this run. Results may vary with the dataset and hyperparameter grid.

## Pipeline Architecture

```text
Dataset (synthetic or CSV)
        |
        v
Train/Test Split + StandardScaler
        |
        v
GridSearchCV for each model
        |
        +--> Random Forest
        +--> XGBoost
        +--> LightGBM
        +--> CatBoost
        |
        v
Test-set prediction
        |
        v
RMSE and R² evaluation
        |
        v
Sorted model leaderboard and bar chart
```

## Requirements

- Python 3
- NumPy
- Pandas
- scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Matplotlib
- Seaborn

Install the libraries with:

```bash
pip install numpy pandas scikit-learn xgboost lightgbm catboost matplotlib seaborn
```

## Usage

1. Open `Untitled25.ipynb` in Google Colab or Jupyter Notebook.
2. Run the notebook cells sequentially.
3. The notebook will:
   - generate a synthetic regression dataset with `make_regression`;
   - split it into 80% training and 20% testing data;
   - scale the features with `StandardScaler`;
   - run 3-fold `GridSearchCV` for each model;
   - evaluate the best model from each search on the test set;
   - display a results table and RMSE comparison chart.

The tuning configuration includes:

- 3-fold cross-validation
- `neg_mean_squared_error` as the grid-search score
- `RMSE` and R² as final test-set metrics

## Metrics

- **RMSE (Root Mean Squared Error):** Measures average prediction error in the target variable's original units. Lower is better.
- **R² Score:** Measures how much target variance is explained by the model. Higher is better.

## Notes

- The notebook currently uses a synthetic dataset; replace `make_regression` with your own data-loading code to benchmark real-world datasets.
- Tree-based models generally do not require feature scaling, but scaling is included for a consistent pipeline.
- Grid search runs with `n_jobs=-1` to use available CPU cores.
- LightGBM warnings related to feature names can be avoided by passing a pandas DataFrame consistently throughout fitting and prediction.
