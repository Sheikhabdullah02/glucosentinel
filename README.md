# Glucosentinel: diabetes prediction from messy patient data

Which patients should be checked for diabetes? This project repairs a messy table of patient measurements, then compares a Random Forest with XGBoost on patients neither model has seen.

![Precision and recall of both models](results/precision_recall_curves.png)

## What I found

Both models beat the baseline. XGBoost scored a little higher, but **most of the gap could be chance**. In a permutation test on five scores, only average precision differed (p = 0.042, before correcting for testing five scores).

| Score             | Random Forest        | XGBoost              |
|:------------------|:---------------------|:---------------------|
| Accuracy          | 0.766 [0.701, 0.831] | 0.799 [0.740, 0.864] |
| Balanced accuracy | 0.769 [0.704, 0.833] | 0.790 [0.722, 0.858] |
| Precision         | 0.636 [0.521, 0.750] | 0.695 [0.581, 0.810] |
| Recall            | 0.778 [0.660, 0.889] | 0.759 [0.647, 0.870] |
| Specificity       | 0.760 [0.674, 0.840] | 0.820 [0.743, 0.891] |
| F1                | 0.700 [0.600, 0.784] | 0.726 [0.629, 0.810] |
| ROC AUC           | 0.828 [0.763, 0.889] | 0.848 [0.785, 0.909] |
| Average precision | 0.696 [0.572, 0.817] | 0.773 [0.669, 0.864] |

Values are on 154 held-out patients, with 95% bootstrap intervals.

## How it works

1. **Clean:** strip units, fix decimal commas, turn impossible readings such as a blood pressure of 0 into missing values, and drop repeated rows (776 become 768).
2. **Split:** keep 20% of patients aside, untouched until the end.
3. **Tune:** random search with repeated 5-fold cross-validation. Both models weight the smaller diabetic group.
4. **Test:** bootstrap intervals for each score and a permutation test for the difference.

The cleaning rules were written as tests first. There are 114 of them, and 21 are skipped without the spreadsheet.

## What's here

| Path | Contents |
|---|---|
| `src/cleaning.py` | Turns raw cells into numbers |
| `src/models.py` | Pipelines and tuning |
| `src/evaluate.py` | Scores, intervals and figures |
| `src/main.py` | Runs everything |
| `tests/` | Cleaning tests |
| `results/` | Tables and figures from the last run |

## Run it

The spreadsheet isn't included because it isn't mine to share. It is a deliberately messy copy of the Pima Indians Diabetes data. With your own copy saved as `data/patients.xlsx`:

```bash
pip install -r requirements.txt
```

```bash
pytest
```

```bash
python src/main.py data/patients.xlsx results --n-iter 8 --n-boot 1000 --n-perm 2000
```

## Limits

- Both models still miss about one in four people with diabetes, so neither is ready for real screening.
- 154 test patients is a small group, which is why the intervals are wide.
- The original data covers only women of Pima heritage aged 21 or over. It may not hold for anyone else.

## AI assistance

The code was written with AI assistance while comparing AI coding tools. The numbers above were reproduced from this repository.
