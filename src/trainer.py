import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, f1_score,
    r2_score, mean_absolute_error, mean_squared_error
)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from .config import (
    RANDOM_STATE, TEST_SIZE, CV_FOLDS, OUTPUT_DIR, PLOTS_DIR,
    REG_MODEL_PATH, CLF_MODEL_PATH, LABEL_ENCODER_PATH,
    PLOT_CONFUSION_MATRIX, PLOT_FEATURE_IMPORTANCE, PLOT_REGR_ERROR,
    EARLY_STOPPING_ROUNDS
)
from .data_loader import load_data, build_xy_regression, build_xy_classification
from .model_builder import build_regression_pipeline, build_classification_pipeline
from .visualizer import save_confusion_matrix, save_feature_importance, save_class_distribution

def _print_sep(t):
    print(f"\n{'='*40}\n {t}\n{'='*40}")

def train_and_evaluate(csv_path: str, use_gpu: bool = True):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    df = load_data(csv_path)

    # ── 1. PCI REGRESSION ──────────────────────────────────────────
    _print_sep("Task 1: Predicted PCI (Regression)")
    X_reg, y_reg = build_xy_regression(df)
    X_rt, X_rv, y_rt, y_rv = train_test_split(X_reg, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    
    reg_pipeline = build_regression_pipeline(use_gpu=use_gpu, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    # Prep for early stopping
    pp = reg_pipeline.named_steps["preprocess"]
    X_rt_pp = pp.fit_transform(X_rt)
    X_rv_pp = pp.transform(X_rv)
    
    model_reg = reg_pipeline.named_steps["model"]
    model_reg.fit(X_rt_pp, y_rt, eval_set=[(X_rv_pp, y_rv)], verbose=False)
    
    y_reg_pred = reg_pipeline.predict(X_rv)
    print(f"  R2 Score: {r2_score(y_rv, y_reg_pred):.4f}")
    print(f"  MAE: {mean_absolute_error(y_rv, y_reg_pred):.4f}")
    
    joblib.dump(reg_pipeline, REG_MODEL_PATH)
    print(f"  [OK] Saved PCI Regressor -> {REG_MODEL_PATH}")

    # ── 2. TREATMENT CLASSIFICATION ────────────────────────────────
    _print_sep("Task 2: Treatment Classification")
    X_clf, y_clf = build_xy_classification(df)
    n_classes = y_clf.nunique()
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_clf)

    X_ct, X_cv, y_ct, y_cv = train_test_split(X_clf, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded)
    sw = compute_sample_weight("balanced", y_ct)

    clf_pipeline = build_classification_pipeline(use_gpu=use_gpu, n_classes=n_classes, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    pp_c = clf_pipeline.named_steps["preprocess"]
    X_ct_pp = pp_c.fit_transform(X_ct)
    X_cv_pp = pp_c.transform(X_cv)
    
    model_clf = clf_pipeline.named_steps["model"]
    model_clf.fit(X_ct_pp, y_ct, eval_set=[(X_cv_pp, y_cv)], sample_weight=sw, verbose=False)
    
    y_pred = clf_pipeline.predict(X_cv)
    print(f"  Accuracy: {accuracy_score(y_cv, y_pred):.4f}")
    print(classification_report(le.inverse_transform(y_cv), le.inverse_transform(y_pred)))

    save_confusion_matrix(le.inverse_transform(y_cv), le.inverse_transform(y_pred), le.classes_, PLOT_CONFUSION_MATRIX)
    save_feature_importance(clf_pipeline, PLOT_FEATURE_IMPORTANCE)

    joblib.dump(clf_pipeline, CLF_MODEL_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"  [OK] Saved Treatment Classifier -> {CLF_MODEL_PATH}")
    
    return reg_pipeline, clf_pipeline
