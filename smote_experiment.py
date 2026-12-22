"""SMOTE vs undersampling. Run next to UCI_Credit_Card.csv and balanced_experiment.py."""
import sys, numpy as np, pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, precision_recall_curve

exec(open("balanced_experiment.py").read().split("rows = []")[0])  # same data, model, scoring

cats = ["SEX", "EDUCATION", "MARRIAGE"] + ["PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"]
rows = []
for seed in range(10):
    Xtr, Xte, ytr, yte = train_test_split(base, y, test_size=0.25, stratify=y, random_state=seed)
    preds = {}
    preds["1. As is"] = model(seed).fit(Xtr, ytr).predict_proba(Xte)[:,1]
    Xb, yb = undersample(Xtr, ytr, seed)
    preds["2. Undersampling"] = model(seed).fit(Xb, yb).predict_proba(Xte)[:,1]
    Xs, ys = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
    preds["3. SMOTE"] = model(seed).fit(Xs, ys).predict_proba(Xte)[:,1]
    # SMOTENC treats category and repayment-status codes as categories, so needs the un-encoded table
    Rtr, Rte = df.loc[Xtr.index], df.loc[Xte.index]
    Rs, rs = SMOTENC(categorical_features=cats, random_state=seed).fit_resample(Rtr, ytr)
    preds["4. SMOTENC"] = model(seed).fit(Rs, rs).predict_proba(Rte)[:,1]
    for name, p in preds.items():
        prec, rec, _ = precision_recall_curve(yte, p)
        rows.append(dict(method=name, **score(yte, p), pr_auc=average_precision_score(yte, p),
                         precision_at_64_recall=prec[rec >= 0.64].max()))
r = pd.DataFrame(rows)
print(r.groupby("method").mean().round(3).to_string())
