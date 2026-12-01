from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    classification_report, precision_recall_curve, roc_curve)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
TARGET = "Machine failure"
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


def make_preprocessor():
    numeric = FEATURES[1:]
    categorical = [FEATURES[0]]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", num_pipe, numeric), ("categorical", cat_pipe, categorical)])


def model_zoo():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=4, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=180, max_depth=14, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=180, max_depth=14, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
        "Support Vector Machine": SVC(C=1.5, kernel="rbf", probability=True, class_weight="balanced", random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=9, weights="distance"),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.06, max_depth=2, random_state=42),
    }


def evaluate_models(df, test_size=0.2, random_state=42):
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)
    if y.nunique() != 2:
        raise ValueError("Machine failure target must contain both classes 0 and 1.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    fitted, rows, predictions = {}, [], {}
    for name, estimator in model_zoo().items():
        pipe = Pipeline([("preprocessor", make_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else pred.astype(float)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0,1]).ravel()
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test,pred), "Precision": precision_score(y_test,pred,zero_division=0),
            "Recall": recall_score(y_test,pred,zero_division=0), "F1-score": f1_score(y_test,pred,zero_division=0),
            "ROC-AUC": roc_auc_score(y_test,prob), "PR-AUC": average_precision_score(y_test,prob),
            "Specificity": tn/(tn+fp) if tn+fp else 0.0, "Balanced Accuracy": balanced_accuracy_score(y_test,pred)})
        fitted[name] = pipe
        predictions[name] = {"pred": pred, "prob": prob}
    results = pd.DataFrame(rows).sort_values(["F1-score", "Recall"], ascending=False).reset_index(drop=True)
    best_name = str(results.iloc[0]["Model"])
    return {"results": results, "fitted": fitted, "predictions": predictions, "best_name": best_name,
            "X_test": X_test, "y_test": y_test, "X_train": X_train, "y_train": y_train}


def cross_validate_best(name, X, y, folds=3):
    estimator = Pipeline([("preprocessor", make_preprocessor()), ("model", clone(model_zoo()[name]))])
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = cross_val_score(estimator, X, y, cv=cv, scoring="f1", n_jobs=-1)
    return scores


def save_model(pipe, model_name, metrics):
    path = ARTIFACTS / "best_machine_failure_pipeline.joblib"
    joblib.dump({"pipeline": pipe, "model_name": model_name, "metrics": metrics}, path)
    return path


def predict_one(pipe, values, threshold=0.5):
    row = pd.DataFrame([values], columns=FEATURES)
    probability = float(pipe.predict_proba(row)[0,1])
    return int(probability >= threshold), probability


def permutation_importances(pipe, X_test, y_test):
    result = permutation_importance(pipe, X_test, y_test, scoring="f1", n_repeats=5, random_state=42, n_jobs=-1)
    return pd.DataFrame({"Feature": X_test.columns, "Importance": result.importances_mean, "Std": result.importances_std}).sort_values("Importance", ascending=False)


def curves(y_true, probability):
    fpr, tpr, roc_thresholds = roc_curve(y_true, probability)
    precision, recall, pr_thresholds = precision_recall_curve(y_true, probability)
    return {"fpr": fpr, "tpr": tpr, "roc_thresholds": roc_thresholds, "precision": precision, "recall": recall, "pr_thresholds": pr_thresholds}
