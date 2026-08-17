# Data

**Source:** [ULB Credit Card Fraud Detection dataset](https://www.openml.org/search?type=data&status=active&id=1597) (Dal Pozzolo, Caelen, Johnson & Bontempi, 2015), via OpenML — public, real transaction data.

Neither `raw/` nor `processed/` is committed (~150 MB each) — regenerate with:

```bash
python src/fetch_data.py     # downloads + converts the ARFF to data/raw/creditcard.csv
python src/clean_data.py     # -> data/processed/creditcard_clean.csv
```

- 284,807 real transactions by European cardholders, September 2013, 48-hour span
- 492 confirmed frauds (0.173%)
- `V1`-`V28`: PCA-transformed features (the bank could not release the originals — merchant, location, category — for cardholder confidentiality)
- `Time`: seconds elapsed since the first transaction; `Amount`: transaction amount in dollars; `Class`: 1 = fraud
