# Predict Future Sales (Kaggle)

[![Kaggle](https://img.shields.io/badge/Kaggle-Predict%20Future%20Sales-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales)

My solution to the Kaggle competition
[**Predict Future Sales**](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales)
(the final project of the *How to Win a Data Science Competition* course).
The goal is to forecast next-month sales for every shop–product pair at 1C Company, a large Russian
software firm, using 2.9 million daily transactions provided by Kaggle.

**Stack:** Python · pandas · NumPy · TensorFlow/Keras (LSTM) · XGBoost · scikit-learn · Jupyter / Google Colab

---

## The problem

Given daily sales from January 2013 to October 2015, predict how many units of each product every shop
will sell in **November 2015**. The test set has **214,200 shop–item pairs**, and the task has a few traps:

- **Sparse demand:** about 86% of shop–item pairs sold nothing in October 2015.
- **New and missing pairs:** many test pairs have no sales history at all, and the list of shops and items changes from month to month.
- **Daily to monthly:** the data is daily transactions, including returns (negative counts), while the target is a monthly total.

## Approach

```mermaid
flowchart LR
    A[sales_train.csv<br/>2.9M daily rows] --> B[Aggregate to monthly<br/>sales per shop-item]
    T[test.csv<br/>214,200 pairs] --> B
    B --> C[Fill missing months with 0<br/>add price, category, shop, item]
    C --> D[X: months 0–32<br/>Y: month 33]
    D --> E1[LSTM]
    D --> E2[XGBoost]
    E1 --> F[Slide window to months 1–33<br/>predict month 34 = Nov 2015]
    E2 --> F
    F --> G[Kaggle submission]
```

1. **Feature engineering** ([`03_feature_engineering.ipynb`](notebooks/03_feature_engineering.ipynb))
   - Sums `item_cnt_day` into monthly totals for every `(shop_id, item_id)` pair in the test set.
   - Builds a full 34-month grid so that months without sales, and pairs never seen in training, get explicit zeros.
   - Joins the average monthly price, item category, shop ID and item ID.
   - Produces a 3-D array `X` of shape `(214,200 pairs, 5 features, 33 months)` and a target `Y` (sales in month 33, October 2015).
2. **Modelling:** the target month is held out and each model learns to map 33 months of history to the next month.
   - **LSTM** ([`04_lstm_model.ipynb`](notebooks/04_lstm_model.ipynb)): a small Keras LSTM (8 units) that reads the sales and price sequences.
   - **XGBoost** ([`05_xgboost_model.ipynb`](notebooks/05_xgboost_model.ipynb)): a gradient-boosted regressor (250 trees) on the 33-month sales history, used as tabular features.
3. **Forecasting** ([`06_generate_submission.ipynb`](notebooks/06_generate_submission.ipynb)): the input window moves forward one month (months 1–33), the model predicts November 2015, and the predictions are rounded to whole units and written in Kaggle's submission format.

## Results

Both models were evaluated on a random 67% / 33% split of the 214,200 shop–item pairs (target: October 2015 sales).

| Model | Test MAE | Test RMSE |
|---|---|---|
| LSTM (sales + price) | 0.421 | 8.70 |
| **XGBoost (sales history)** | **0.260** | **1.90** |

XGBoost did clearly better: about 38% lower MAE and an RMSE more than four times smaller. The LSTM's low MAE
but high RMSE points to large errors on a small number of high-volume items, while the tree model
handled the sparse, zero-heavy target better.

## Repository structure

```
predict_future_sales/
├── README.md
├── requirements.txt
├── data/
│   └── DATA_DESCRIPTION.md        # dataset, fields and download steps (CSVs are not committed)
└── notebooks/
    ├── 01_data_overview.ipynb         # first look at each raw file
    ├── 02_exploratory_analysis.ipynb  # sales by month, shop and item
    ├── 03_feature_engineering.ipynb   # daily -> monthly time series, builds X.npy / Y.npy
    ├── 04_lstm_model.ipynb            # LSTM training and evaluation
    ├── 05_xgboost_model.ipynb         # XGBoost training and evaluation
    ├── 06_generate_submission.ipynb   # November 2015 forecast and submission file
    └── experiments/
        └── normalization_experiments.ipynb
```

## How to run

1. Install the dependencies (Python 3.9+):

   ```bash
   pip install -r requirements.txt
   ```

2. Download the competition data into `data/` (requires a [Kaggle API token](https://www.kaggle.com/docs/api)):

   ```bash
   kaggle competitions download -c competitive-data-science-predict-future-sales -p data
   ```

   ```bash
   unzip data/competitive-data-science-predict-future-sales.zip -d data
   ```

3. Run the notebooks in `notebooks/` in numerical order. Notebooks 04 and 05 were trained on Google Colab:
   to run them locally, skip the `drive.mount` cells and use the commented-out local `main_dir` line.

## What I'd improve next

- **Time-based validation:** validate on the last month instead of a random split of shop–item pairs, so the score reflects real forecasting performance.
- **Clip predictions:** keep predictions between 0 and 20, the range the competition scores on. The models sometimes predict negative sales.
- **Richer features:** lagged sales (1, 2, 3, 6 and 12 months), shop-level and category-level averages, price changes, and item/shop text features from the names.
- **Tuning and ensembling:** tune XGBoost hyperparameters, try LightGBM, and blend it with the LSTM.
- **From notebooks to a pipeline:** move feature building and training into reusable Python modules with a single entry point.
