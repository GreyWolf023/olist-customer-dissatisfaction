# Dataset Instructions

The raw Olist datasets (~126 MB across 9 relational CSVs) are excluded from version control to keep the repository lightweight.

## How to Download

1. Download the **[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)** from Kaggle (`CC BY-NC-SA 4.0`).
2. Extract the 9 CSV files into this `data/` directory:
   - `olist_orders_dataset.csv`
   - `olist_customers_dataset.csv`
   - `olist_order_items_dataset.csv`
   - `olist_order_payments_dataset.csv`
   - `olist_order_reviews_dataset.csv`
   - `olist_products_dataset.csv`
   - `olist_sellers_dataset.csv`
   - `olist_geolocation_dataset.csv`
   - `product_category_name_translation.csv`
3. Run [`notebooks/Olist_dm_analysis.ipynb`](../notebooks/Olist_dm_analysis.ipynb) (which loads CSVs from `../data` and exports `train_for_orange.csv` / `test_for_orange.csv` for [`workflows/olist_orange_workflow.ows`](../workflows/olist_orange_workflow.ows)).
