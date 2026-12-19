# CreditGuard AI - Model Report
_Generated automatically at 2026-12-19T05:49:16+00:00 from the training run. Every number below was computed by the code; none is hand-written._

## Selected model
**LightGBM** with imbalance strategy **Class weighting**, decision threshold **0.6385** (tuned on validation data).

Chosen by the highest validation Average Precision (AUPRC = 0.8870) among 5 tuned candidates, because AUPRC is threshold-independent and focuses on the rare fraud class. The decision threshold 0.6385 maximises F1 on validation data (validation precision 0.953, recall 0.862). Runner-up: XGBoost (AUPRC 0.8844, gap 0.0026). The gap is small and validation contains only 94 fraud cases, so the ranking between these two should be treated as uncertain.

## Final test-set performance (untouched until final evaluation)
- Test transactions: 56,746 (fraud: 95, prevalence 0.167%)
- Precision 0.9231 | Recall 0.7579 | F1 0.8324
- AUPRC 0.8256 | ROC-AUC 0.9687 | Accuracy 0.9995
- Confusion matrix: TN=56,645, FP=6, FN=23, TP=72
- For comparison, a model that always answers 'legitimate' would score 0.9983 accuracy with 0.0 recall - which is why accuracy alone never decides the winner here.

### What the confusion-matrix cells mean
- **True Positive (TP)**: A fraudulent transaction correctly identified as fraud.
- **True Negative (TN)**: A legitimate transaction correctly identified as legitimate.
- **False Positive (FP)**: A legitimate transaction wrongly flagged as fraud - an annoyed customer, a blocked purchase and manual-review cost.
- **False Negative (FN)**: A fraudulent transaction wrongly accepted as legitimate - direct financial loss, so usually the costlier error in fraud detection.

## All tuned models (test set, thresholds tuned on validation)
| model | strategy | threshold | val_auprc | test_accuracy | test_precision | test_recall | test_f1 | test_roc_auc | test_auprc | TN | FP | FN | TP | train_auprc | selected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM | Class weighting | 0.6385 | 0.8870 | 0.9995 | 0.9231 | 0.7579 | 0.8324 | 0.9687 | 0.8256 | 56645 | 6 | 23 | 72 | 1.0000 | True |
| XGBoost | Original (imbalanced) | 0.7094 | 0.8844 | 0.9995 | 0.9855 | 0.7158 | 0.8293 | 0.9646 | 0.8277 | 56650 | 1 | 27 | 68 | 1.0000 | False |
| Random Forest | SMOTE | 0.7154 | 0.8784 | 0.9995 | 0.9577 | 0.7158 | 0.8193 | 0.9805 | 0.8180 | 56648 | 3 | 27 | 68 | 0.9851 | False |
| Decision Tree | Original (imbalanced) | 0.3000 | 0.8099 | 0.9993 | 0.8500 | 0.7158 | 0.7771 | 0.9198 | 0.7349 | 56639 | 12 | 27 | 68 | 0.8485 | False |
| Logistic Regression | SMOTE | 0.9758 | 0.8028 | 0.9993 | 0.8161 | 0.7474 | 0.7802 | 0.9576 | 0.6962 | 56635 | 16 | 24 | 71 | 0.7478 | False |

## Imbalance-strategy comparison (validation AUPRC, default parameters)
| model | class_weight | none | smote | smote_under | undersample |
|---|---|---|---|---|---|
| Decision Tree | 0.4767 | 0.8088 | 0.6724 | 0.4914 | 0.4973 |
| LightGBM | 0.8870 | 0.1158 | 0.8804 | 0.8627 | 0.8543 |
| Logistic Regression | 0.7898 | 0.8008 | 0.8028 | 0.7980 | 0.7733 |
| Random Forest | 0.8579 | 0.8706 | 0.8782 | 0.8426 | 0.8282 |
| XGBoost | 0.8809 | 0.8844 | 0.8676 | 0.8613 | 0.8731 |

## Robustness: chronological split (train on past, test on future)
- Same model/strategy retrained on the first 60% of time, threshold tuned on the next 20%, evaluated on the final 20% (74 fraud cases).
- Precision 0.8281 | Recall 0.7162 | F1 0.7681 | AUPRC 0.6110 | ROC-AUC 0.9734

## Caveats
- Fraud is rare, so metrics rest on few positive cases and carry sampling noise; small differences between models may not be meaningful.
- Probabilities from models trained with resampling or class weights are not calibrated.
- This is an educational prototype on a public, anonymised dataset.