# CreditGuard AI - Exploratory Data Analysis
_Generated 2026-12-18T14:29:16+00:00_

## Dataset overview
- Rows: 284,807 | Columns: 31
- Class counts: {'0': 284315, '1': 492} | Fraud: 0.1727%
- Missing values: 0 | Duplicate rows: 1,081

## Key observations
- Severe imbalance: 492 of 284,807 transactions (0.173%) are fraud, roughly 1 in 579. A model that always predicts 'legitimate' would reach 99.83% accuracy while detecting no fraud, so accuracy is misleading.
- 1,081 exact duplicate rows exist; they are removed before splitting so identical rows cannot leak between train and test.
- No missing values were found in the feature or target columns.
- Median amount: fraud 9.25 vs legitimate 22.00; mean: fraud 122.21 vs legitimate 88.29. Amount alone separates the classes poorly (Cohen's d = 0.13).
- Features with the largest standardised difference between fraud and legitimate: V14 (d=-2.26), V4 (d=+2.01), V11 (d=+1.88).
- Fraud rate varies by hour of the recording window: highest in hour 26 (2.05%), lowest in hour 31 (0.00%). Hours with few transactions are excluded; small counts make this noisy.
- V1-V28 are anonymised PCA components. Everything above is a statistical association observed in this dataset; it does not explain WHY fraud occurs.