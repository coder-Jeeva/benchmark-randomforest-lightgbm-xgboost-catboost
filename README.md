# Random Forest vs. XGBoost vs. LightGBM vs. CatBoost

A Jupyter Notebook benchmark comparing Random Forest, XGBoost, LightGBM, and CatBoost for a regression task. The project uses the real-world California housing dataset from scikit-learn, tunes hyperparameters with `GridSearchCV`, and compares models using RMSE and R².

## Dataset

The notebook loads `fetch_california_housing` from scikit-learn. It contains 20,640 records and 8 numeric features:

- Median income
- Housing median age
- Average rooms
- Average bedrooms
- Population
- Average occupancy
- Latitude
- Longitude

The target is `MedHouseVal_100k`, the median house value in units of $100,000.

The data is split 80/20 into training and test sets, and `StandardScaler` is applied to both sets.

## Models Compared

| Model | Tuned Parameters |
|---|---|
| Random Forest | `n_estimators`, `max_depth` |
| XGBoost | `n_estimators`, `learning_rate`, `max_depth` |
| LightGBM | `n_estimators`, `learning_rate`, `max_depth` |
| CatBoost | `iterations`, `learning_rate`, `depth` |

## Example Results

The following results were produced in the current notebook run on the California housing dataset:

| Model | RMSE | R² Score | Best Parameters |
|---|---:|---:|---|
| CatBoost | 0.538919 | 0.785875 | `depth=6`, `iterations=100`, `learning_rate=0.1` |
| XGBoost | 0.550271 | 0.776759 | `learning_rate=0.1`, `max_depth=5`, `n_estimators=100` |
| LightGBM | 0.551422 | 0.775824 | `learning_rate=0.1`, `max_depth=5`, `n_estimators=100` |
| Random Forest | 0.576420 | 0.755038 | `max_depth=10`, `n_estimators=100` |

> CatBoost achieved the lowest test RMSE and the highest R² in this run. Results may vary with package versions and the execution environment.

## Pipeline

```text
California housing dataset
        |
        v
Train/test split (80/20) + StandardScaler
        |
        v
GridSearchCV for each model (3-fold CV)
        |
        +--> Random Forest
        +--> XGBoost
        +--> LightGBM
        +--> CatBoost
        |
        v
Test-set predictions
        |
        v
RMSE and R² leaderboard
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

Install the main libraries with:

```bash
pip install numpy pandas scikit-learn xgboost lightgbm catboost matplotlib
```

## Usage

1. Open `compare.py.ipynb` in Google Colab or Jupyter Notebook.
2. Run the cells sequentially. The notebook installs CatBoost, LightGBM, and XGBoost.
3. The notebook loads and inspects the California housing dataset.
4. It splits and scales the data, then runs 3-fold `GridSearchCV` for all four models.
5. It evaluates the best estimator for each model and sorts the results by RMSE.

The grid-search configuration uses:

- 3-fold cross-validation
- `neg_mean_squared_error` scoring
- `RMSE` and R² for final test-set evaluation
- `n_jobs=-1` for parallel model selection

## Metrics

- **RMSE (Root Mean Squared Error):** Average prediction error in the target variable's original units. Lower is better.
- **R² Score:** Proportion of target variance explained by the model. Higher is better.

## Notes

- The benchmark currently uses the real California housing dataset included with scikit-learn.
- Tree-based models may not require scaling, but `StandardScaler` is included for a consistent comparison pipeline.
- Hyperparameter results depend on the search grids and should not be treated as a final model benchmark.
