Put the nine Olist CSV files in `data/raw/`.

Download "Brazilian E-Commerce Public Dataset by Olist" from Kaggle
(kaggle.com/datasets/olistbr/brazilian-ecommerce), unzip it, and move the CSVs here.
The data is licensed CC BY-NC-SA 4.0, so it is not committed to this repo.

Olist also has the same files in its own GitHub repository, without a login:

    git clone --depth 1 https://github.com/olist/work-at-olist-data

They're in its `datasets` folder. Everything computed from order dates and statuses comes out the same
as with the Kaggle files, but freight amounts add up to 0.2% more and two more orders have no location.
The original results in `reports/` come from the Kaggle files, the corrected backtest from this copy.
