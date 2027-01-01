# Parkinson's Disease Prediction

Compares logistic regression, XGBoost, and a support vector machine for classifying Parkinson's disease from voice features.

## Results

The data covers 252 patients. Scores below are from a held-out set of 51 patients.

| Model | ROC AUC |
| --- | --- |
| **Logistic regression** | **0.81** |
| XGBoost | 0.79 |
| SVM (RBF kernel) | 0.76 |

Logistic regression reached 88% accuracy. For patients with Parkinson's disease, it had a precision of 0.90, a recall of 0.95, and an F1-score of 0.92. It correctly identified 35 of the 37 patients with the disease and 10 of the 14 without it.

![Confusion matrix for logistic regression](outcome2.png)

## Method

1. Average the recordings for each patient, so no patient appears in both the training and test data.
2. Remove features that are strongly correlated with each other.
3. Keep the 30 most useful features, chosen with a chi-square test.
4. Oversample the smaller class in the training data only.
5. Train the three models and compare them on the held-out patients.

## Run it

```bash
pip install -r requirements.txt
python parkinsons_prediction.py
```

## Limitations

- The test set is small, so scores change noticeably with a different split.
- Features are selected before the data is split, which can make the scores slightly optimistic.
- This is a learning project and not a diagnostic tool.

## Stack

Python, scikit-learn, XGBoost, imbalanced-learn, pandas, Matplotlib, and seaborn.
