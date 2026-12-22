"""Credit default: what changes recall? Run next to UCI_Credit_Card.csv, or pass its path."""
import sys, numpy as np, pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "UCI_Credit_Card.csv").drop(columns="ID")
y = df.pop("default.payment.next.month")
base = pd.get_dummies(df, columns=["SEX", "EDUCATION", "MARRIAGE"], dtype=float)

def engineer(x):
    x = x.copy()
    pay = x[["PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"]]
    bill = x[[f"BILL_AMT{i}" for i in range(1,7)]]
    paid = x[[f"PAY_AMT{i}" for i in range(1,7)]]
    x["months_late"] = (pay > 0).sum(axis=1)
    x["worst_delay"] = pay.max(axis=1)
    x["utilization"] = bill.mean(axis=1) / x.LIMIT_BAL
    x["pay_ratio"] = paid.sum(axis=1) / bill.clip(lower=0).sum(axis=1).clip(lower=1)
    x["bill_trend"] = (x.BILL_AMT1 - x.BILL_AMT6) / x.LIMIT_BAL
    return x
rich = engineer(base)

def model(seed, **kw):
    p = dict(n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8,
             colsample_bytree=0.8, random_state=seed, n_jobs=2)
    p.update(kw); return XGBClassifier(**p)

def undersample(X, t, seed):
    """Keep every defaulter and an equal number of randomly chosen non-defaulters."""
    pos = t[t == 1].index
    neg = t[t == 0].sample(len(pos), random_state=seed).index
    idx = pos.union(neg)
    return X.loc[idx], t.loc[idx]

def score(t, p, thr=0.5):
    h = (p >= thr).astype(int)
    return dict(accuracy=accuracy_score(t,h), precision=precision_score(t,h),
                recall=recall_score(t,h), f1=f1_score(t,h), auc=roc_auc_score(t,p))

rows = []
for seed in range(10):
    for X, tag in [(base, ""), (rich, " + new features")]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
        p = model(seed).fit(Xtr, ytr).predict_proba(Xte)[:,1]
        rows.append(("1. As is" + tag, score(yte, p)))
        # threshold picked on training folds only, never on the test set
        oof = cross_val_predict(model(seed), Xtr, ytr, method="predict_proba",
                                cv=StratifiedKFold(5, shuffle=True, random_state=seed))[:,1]
        grid = np.arange(0.10, 0.61, 0.01)
        thr = grid[np.argmax([f1_score(ytr, oof >= g) for g in grid])]
        rows.append(("2. Tuned threshold" + tag, score(yte, p, thr) | {"threshold": thr}))
        w = (ytr == 0).sum() / (ytr == 1).sum()
        p = model(seed, scale_pos_weight=w).fit(Xtr, ytr).predict_proba(Xte)[:,1]
        rows.append(("3. Class weights" + tag, score(yte, p)))
        Xb, yb = undersample(Xtr, ytr, seed)
        p = model(seed).fit(Xb, yb).predict_proba(Xte)[:,1]
        rows.append(("4. Balanced training rows" + tag, score(yte, p)))
    # balancing the whole dataset first, so the test set is 50/50 too
    Xb, yb = undersample(base, y, seed)
    Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.25, stratify=yb, random_state=seed)
    p = model(seed).fit(Xtr, ytr).predict_proba(Xte)[:,1]
    rows.append(("5. Balanced train AND test", score(yte, p)))

r = pd.DataFrame([{"method": m, **s} for m, s in rows])
print(r.groupby("method").mean().round(3).to_string())
print("\nrecall/accuracy std across 10 splits:")
print(r.groupby("method")[["recall","accuracy"]].std().round(3).to_string())
