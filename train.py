"""
FraudShield - model training.   Run:  python train.py

Data: uses data/creditcard.csv (Kaggle) if present, otherwise a synthetic sample is generated.
Split: 70% train / 15% validation / 15% test (stratified).
  - Train: fit models.
  - Validation: choose the best model (PR-AUC) and the alert threshold (best F1).
  - Test: touched once, for the final report.
Also runs an Isolation Forest (unsupervised) experiment on the same test split.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
REAL_PATH = "data/creditcard.csv"
SAMPLE_PATH = "data/sample_transactions.csv"
MODEL_PATH = "models/fraud_model.pkl"
METRICS_PATH = "models/metrics.json"


def load():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    if os.path.exists(REAL_PATH):
        print("Using real dataset:", REAL_PATH)
        return pd.read_csv(REAL_PATH), "Kaggle creditcard.csv"
    from make_sample_data import make_sample
    print("data/creditcard.csv not found - using a SYNTHETIC sample dataset.")
    df = make_sample()
    df.to_csv(SAMPLE_PATH, index=False)
    return df, "Synthetic sample data"


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    return float(thr[i])


def scores(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
    }


def main():
    df, source = load()
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Loaded {before:,} rows ({before - len(df):,} duplicates removed). Fraud rate: {df['Class'].mean():.4%}")

    X, y = df.drop(columns=["Class"]), df["Class"]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=SEED, stratify=y_tmp)
    print(f"Train {len(X_tr):,} | Validation {len(X_val):,} | Test {len(X_te):,}")

    models = {
        "Logistic Regression": Pipeline([("scale", StandardScaler()),
                                         ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Random Forest": Pipeline([("scale", StandardScaler()),
                                   ("model", RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=2,
                                                                    class_weight="balanced_subsample", n_jobs=-1,
                                                                    random_state=SEED))]),
    }

    val_pr, thresholds = {}, {}
    for name, pipe in models.items():
        print(f"Training {name} ...")
        pipe.fit(X_tr, y_tr)
        p_val = pipe.predict_proba(X_val)[:, 1]
        val_pr[name] = average_precision_score(y_val, p_val)
        thresholds[name] = best_threshold(y_val, p_val)
        print(f"  validation PR-AUC {val_pr[name]:.4f} | tuned threshold {thresholds[name]:.3f}")

    best_name = max(val_pr, key=val_pr.get)
    best = models[best_name]
    print(f"\nBest model (validation PR-AUC): {best_name}")

    results = {}
    for name, pipe in models.items():
        p_te = pipe.predict_proba(X_te)[:, 1]
        results[name] = scores(y_te, p_te, thresholds[name])
        print(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in results[name].items()))

    # Isolation Forest: unsupervised, no labels used for fitting
    iso = IsolationForest(n_estimators=200, contamination=float(y_tr.mean()), random_state=SEED, n_jobs=-1)
    iso.fit(X_tr)
    s_te = -iso.score_samples(X_te)
    iso_pred = (iso.predict(X_te) == -1).astype(int)
    results["Isolation Forest"] = {
        "precision": precision_score(y_te, iso_pred, zero_division=0),
        "recall": recall_score(y_te, iso_pred, zero_division=0),
        "f1": f1_score(y_te, iso_pred, zero_division=0),
        "pr_auc": average_precision_score(y_te, s_te),
        "roc_auc": roc_auc_score(y_te, s_te),
    }
    print("Isolation Forest: " + ", ".join(f"{k} {v:.3f}" for k, v in results["Isolation Forest"].items()))

    thr = thresholds[best_name]
    p_te = best.predict_proba(X_te)[:, 1]
    pred = (p_te >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    prec, rec, _ = precision_recall_curve(y_te, p_te)
    step = max(1, len(prec) // 200)

    est = best.named_steps["model"]
    imp = np.abs(est.coef_[0]) if hasattr(est, "coef_") else est.feature_importances_
    importance = (pd.DataFrame({"feature": X.columns, "importance": imp})
                  .sort_values("importance", ascending=False).head(12))

    metrics = {
        "data_source": source, "best_model": best_name, "threshold": thr, "results": results,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "pr_curve": {"precision": prec[::step].tolist(), "recall": rec[::step].tolist()},
        "importance": importance.to_dict(orient="records"),
        "fraud_rate": float(y.mean()), "n_train": int(len(X_tr)), "n_val": int(len(X_val)), "n_test": int(len(X_te)),
    }
    joblib.dump({"pipeline": best, "model_name": best_name, "threshold": thr, "feature_columns": list(X.columns)}, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved {MODEL_PATH} and {METRICS_PATH}. Now run: streamlit run app.py")


if __name__ == "__main__":
    main()
