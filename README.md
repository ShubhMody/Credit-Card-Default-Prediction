# Credit Card Default Prediction

Predicting which credit card customers will miss their next payment and finding out why 82% accuracy isn't the win it looks like.

## The problem

A lender wants to know who's about to default, early enough to act. The modeling question looks simple: binary classification on payment history.

The catch is that only **22% of customers default**. That imbalance makes the obvious metric useless — a model that predicts "nobody defaults" and nothing else is already 78% accurate while being worth exactly zero.

So the real question isn't how accurate a model can get. It's whether it can find defaulters *at all*.

## The data

[UCI Credit Card Default dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) — 30,000 cardholders in Taiwan, April–September 2005.

| | |
|---|---|
| **Rows** | 30,000 |
| **Features** | 23 — credit limit, demographics, 6 months of repayment status, bill amounts, payment amounts |
| **Target** | `default.payment.next.month` |
| **Defaults** | 6,636 (**22.12%**) vs 23,364 non-defaults (77.88%) |

## Approach

**Exploration** — missing-value check, distribution plots across all features, and a full correlation matrix. Compared defaulters against non-defaulters on credit limit, age, education, sex, and marital status; used KDE plots to see where bill and payment amounts separate the two groups.

**Preparation** — dropped `ID`, one-hot encoded the categorical columns (`SEX`, `EDUCATION`, `MARRIAGE`), MinMax-scaled the 20 numeric features, and split 75/25 into train and test.

**Modeling** — XGBoost classifier (learning rate 0.1, max depth 5, 100 estimators), evaluated with a confusion matrix and full classification report rather than accuracy alone.

**Tuning** — `GridSearchCV` across `gamma`, `subsample`, `colsample_bytree`, and `max_depth` — 81 combinations at 5-fold cross-validation.

## Results

| Metric | Baseline (predict "no default") | XGBoost | After grid search |
|---|---|---|---|
| Accuracy | 77.9% | **82.2%** | 82.0% |
| Precision (defaulters) | — | 0.68 | 0.69 |
| **Recall (defaulters)** | 0.00 | **0.37** | **0.37** |
| F1 (defaulters) | — | 0.48 | 0.48 |

## What I actually learned

**Accuracy was the wrong metric.** 82.2% sounds respectable until you compare it to the 77.9% you get by predicting nothing at all. The model earned about four points over a constant guess.

**Recall is where the project lives.** At 0.37, the model catches roughly a third of the customers who go on to default — it misses the other two thirds. For a lender, those misses *are* the cost. Precision of 0.68 says the flags it does raise are mostly right, so the model is cautious rather than wrong: it only commits when confident, and stays quiet the rest of the time.

**Hyperparameter tuning didn't rescue it.** 81 parameter combinations across 5 folds moved precision by 0.01 and recall not at all. That's a useful negative result — it says the ceiling here isn't in the hyperparameters. The imbalance itself is untreated, and no amount of grid search fixes a decision threshold that was never adjusted for a 22/78 split.

## Update: balancing the training data

Undersampling non-defaulters in the training set raised recall from 36% to 64%, averaged over 10 splits. Precision fell from 68% to 46% and accuracy from 82% to 75%, while AUC stayed about the same (0.78). Code: `balanced_experiment.py`.

I also tested SMOTE, which creates synthetic defaulters instead of dropping non-defaulters. At the default 0.5 cutoff it raised recall only to 40%, and SMOTENC, which treats coded columns as categories, reached 56%. Undersampling reached 64%. Compared at the same 64% recall, the original model (46.1% precision) does as well as undersampling (46.0%), so the gain comes from moving the decision boundary rather than from better ranking. Code: `smote_experiment.py` (needs `imbalanced-learn`).

## What I'd do next

The limitation above is a class-imbalance problem, not an algorithm problem. The things that would actually move recall:

- **Tune the decision threshold** instead of accepting 0.5 — the cheapest fix, and probably the biggest gain
- **Weight the classes** (`scale_pos_weight`) so defaults cost more to miss during training
- **Evaluate on ROC-AUC and precision-recall curves**, which describe imbalanced performance far better than a single accuracy figure
- **Frame it as expected cost** — a false negative and a false positive aren't worth the same to a lender, and the threshold should reflect that ratio

## Stack

`Python` · `XGBoost` · `scikit-learn` · `pandas` · `NumPy` · `Seaborn` · `Matplotlib` · `Google Colab`
