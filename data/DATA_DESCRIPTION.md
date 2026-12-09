# Data

The data comes from the Kaggle competition
[Predict Future Sales](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales).
It is not committed to this repository. Download it from Kaggle and place the CSV files in this folder:

```bash
kaggle competitions download -c competitive-data-science-predict-future-sales -p data
```

```bash
unzip data/competitive-data-science-predict-future-sales.zip -d data
```

## Task

Predict total sales for every product and store in the next month. You are given daily historical
sales data and must forecast the total number of products sold in every shop for the test set.
The list of shops and products changes slightly every month, so the model has to cope with that.

## Files

| File | Description |
|---|---|
| `sales_train.csv` | Training set: daily sales from January 2013 to October 2015 |
| `test.csv` | Test set: the shops and products to forecast for November 2015 |
| `sample_submission.csv` | A sample submission file in the correct format |
| `items.csv` | Extra information about the items/products |
| `item_categories.csv` | Extra information about the item categories |
| `shops.csv` | Extra information about the shops |

## Fields

| Field | Description |
|---|---|
| `ID` | Represents a `(shop_id, item_id)` pair in the test set |
| `shop_id` | Unique identifier of a shop |
| `item_id` | Unique identifier of a product |
| `item_category_id` | Unique identifier of an item category |
| `item_cnt_day` | Number of products sold that day. The target is the **monthly** total of this value |
| `item_price` | Current price of an item |
| `date` | Date in `dd.mm.yyyy` format |
| `date_block_num` | Consecutive month number: January 2013 is 0, February 2013 is 1, …, October 2015 is 33 |
| `item_name` | Name of the item |
| `shop_name` | Name of the shop |
| `item_category_name` | Name of the item category |

## Submission format

For each `ID` in the test set, predict the total number of sales:

```
ID,item_cnt_month
0,0.5
1,0.5
2,0.5
```

## Generated files

Running the notebooks writes these files here as well (all ignored by git):

- `X.npy`, `Y.npy`: training arrays built by `03_feature_engineering.ipynb`
- `model*.h5`, `model_history.npy`: trained LSTM weights and loss history
- `result.csv`, `xg_result.csv`: Kaggle submission files
