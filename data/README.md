# Data

The **Company A** telecom dataset is GCI World 2026 course material and is **not included** in this repository.

Place the two files here before running the notebook:

```
data/
├── Client.csv   # customer profile: demographics, handset, credit class (100,000 rows)
└── Record.csv   # usage & billing record: minutes, revenue, care calls, churn label (100,000 rows)
```

Both files share the key `Customer_ID` and are joined one-to-one (100,000 customers × 100 columns).
The target column `churn` marks customers who left 31–60 days after the observation date.

Alternatively, set the `DATA_DIR` environment variable to any folder that contains the two files.
CSV files in this folder are ignored by git (see `.gitignore`).
