# ML Evaluation Metrics — Quick Viva Sheet

Assume positive class = machine failure.

| Term | Formula | Meaning |
|---|---|---|
| TP | — | Actual failure predicted as failure |
| TN | — | Actual no-failure predicted as no-failure |
| FP | — | Actual no-failure incorrectly predicted as failure (false alarm) |
| FN | — | Actual failure incorrectly predicted as no-failure (missed failure) |
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Overall fraction of correct predictions |
| Precision | TP / (TP + FP) | Of predicted failures, how many were truly failures? |
| Recall | TP / (TP + FN) | Of actual failures, how many did the model detect? |
| F1-score | 2 × Precision × Recall / (Precision + Recall) | Harmonic mean of precision and recall |
| Specificity | TN / (TN + FP) | Of actual no-failures, how many were correctly identified? |
| Balanced Accuracy | (Recall + Specificity) / 2 | Average of sensitivity and specificity |
| ROC-AUC | Area under ROC curve | Ranking quality across thresholds using TPR vs FPR |
| PR-AUC / Average Precision | Area/summary under precision-recall curve | Useful when positive class is rare |

## A tiny example
Suppose TP=8, TN=80, FP=10, FN=2. Then:
- Accuracy = (8+80)/100 = 0.88
- Precision = 8/(8+10) = 0.444
- Recall = 8/(8+2) = 0.80
- F1 = 2×0.444×0.80/(0.444+0.80) ≈ 0.571

This shows why accuracy alone can hide a poor failure-detection model. Precision and recall reveal the trade-off between false alarms and missed failures.

## Threshold trade-off
A probability threshold converts probability into class 0 or 1. Lowering the threshold usually predicts more positives, which can increase recall and false positives while reducing precision. Choose a threshold based on maintenance cost and the relative harm of missed failures vs false alarms; do not choose it only to maximise a score blindly.
