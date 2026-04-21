import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, accuracy_score, f1_score,
    r2_score, mean_absolute_error, mean_squared_error
)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from typing import Tuple
from src.config import (
    RANDOM_STATE, TEST_SIZE, OUTPUT_DIR, PLOTS_DIR,
    REG_MODEL_PATH, CLF_MODEL_PATH, LABEL_ENCODER_PATH,
    PLOT_CONFUSION_MATRIX, PLOT_FEATURE_IMPORTANCE, PLOT_REGR_ERROR,
    EARLY_STOPPING_ROUNDS,
    REG_NUMERIC_FEATURES, REG_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES, CLF_CATEGORICAL_FEATURES,
    PCI_TARGET, TREATMENT_TARGET,
    CRACK_SEALING_TARGET, RENEWAL_MINOR_REHABILITATION_TARGET, STRUCTURAL_OVERLAY_TARGET,
    CRACK_SEALING_MODEL_PATH, CRACK_SEALING_LE_PATH,
    RENEWAL_MODEL_PATH, RENEWAL_LE_PATH,
    OVERLAY_MODEL_PATH, OVERLAY_LE_PATH
)
from src.data_loader import (
    load_data, map_columns, engineer_features, ensure_required_columns,
    ENGINEERED_NUMERIC, ENGINEERED_CATEGORICAL
)
from model_builder import build_regression_pipeline, build_classification_pipeline
from visualizer import save_confusion_matrix, save_feature_importance, save_class_distribution

# -- Full feature lists (raw + engineered) per task --------------------
REG_ALL_NUM = REG_NUMERIC_FEATURES + ENGINEERED_NUMERIC
REG_ALL_CAT = REG_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
CLF_ALL_NUM = CLF_NUMERIC_FEATURES + ENGINEERED_NUMERIC
CLF_ALL_CAT = CLF_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL


# ======================================================================
#  PCI-based pseudo-labeling (domain rules)
# ======================================================================
def pci_pseudo_label(pci):
    """Assign treatment label from PCI score using domain knowledge.

    Accuracy validated at 96.3% on labeled data (excluding WIDENING).
    """
    if pd.isna(pci):
        return None
    if pci <= 0:
        return "UPGRADING"
    elif pci < 20:
        return "RECONSTRUCTION"
    elif pci < 40:
        return "STRUCTURAL OVERLAY"
    elif pci < 80:
        return "RENEWAL_MINOR REHABILITATION"
    elif pci < 90:
        return "PREVENTIVE MAINTENANCE"
    elif pci <= 100:
        return "ROUTINE MAINTENANCE"
    return None


# ======================================================================
#  Build X, y helpers
# ======================================================================
def build_xy_regression(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """X, y for PCI regression. PCI is NOT an input."""
    df = map_columns(df)
    df = ensure_required_columns(df, REG_ALL_NUM + REG_ALL_CAT)
    df = engineer_features(df)
    df = df[df[PCI_TARGET].notnull()].copy()
    X = df[REG_ALL_NUM + REG_ALL_CAT].copy()
    y = df[PCI_TARGET].astype(float)
    return X, y


def build_xy_classification(df: pd.DataFrame, use_pseudo_labels: bool = True
                            ) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """X, y, sample_weights for Treatment classification.

    If use_pseudo_labels=True, unlabeled rows are assigned PCI-rule
    pseudo-labels and added with 0.5x weight.
    """
    df = map_columns(df)
    df = ensure_required_columns(df, CLF_ALL_NUM + CLF_ALL_CAT)
    df = engineer_features(df)

    # -- Real labeled rows -----------------------------------------------
    labeled = df[df[TREATMENT_TARGET].notnull() & df[PCI_TARGET].notnull()].copy()
    X_lab = labeled[CLF_ALL_NUM + CLF_ALL_CAT].copy()
    y_lab = labeled[TREATMENT_TARGET].astype(str)
    w_lab = np.ones(len(X_lab))  # weight = 1.0 for real labels

    if not use_pseudo_labels:
        return X_lab, y_lab, w_lab

    # -- Pseudo-labeled rows ---------------------------------------------
    unlabeled = df[df[TREATMENT_TARGET].isnull() & df[PCI_TARGET].notnull()].copy()
    unlabeled["pseudo_treatment"] = unlabeled[PCI_TARGET].apply(pci_pseudo_label)
    pseudo = unlabeled[unlabeled["pseudo_treatment"].notnull()].copy()
    # Keep only classes that exist in labeled data
    valid_classes = set(y_lab.unique())
    pseudo = pseudo[pseudo["pseudo_treatment"].isin(valid_classes)]

    X_pseudo = pseudo[CLF_ALL_NUM + CLF_ALL_CAT].copy()
    y_pseudo = pseudo["pseudo_treatment"].astype(str)
    w_pseudo = np.full(len(X_pseudo), 0.5)  # weight = 0.5 for pseudo labels

    print(f"  Real labeled rows:   {len(X_lab)}")
    print(f"  Pseudo-labeled rows: {len(X_pseudo)}")
    print(f"  Pseudo-label distribution:")
    print(f"    {y_pseudo.value_counts().to_dict()}")

    # Combine
    X = pd.concat([X_lab, X_pseudo], ignore_index=True)
    y = pd.concat([y_lab, y_pseudo], ignore_index=True)
    w = np.concatenate([w_lab, w_pseudo])

    return X, y, w


def _print_sep(t):
    print(f"\n{'='*60}\n  {t}\n{'='*60}")


def _save_regression_error_plot(y_true, y_pred, output_path):
    """Actual vs Predicted scatter + residual histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, color="#4c72b0")
    lims = [min(y_true.min(), y_pred.min()) - 5, max(y_true.max(), y_pred.max()) + 5]
    ax.plot(lims, lims, '--', color='red', linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual PCI", fontsize=12)
    ax.set_ylabel("Predicted PCI", fontsize=12)
    ax.set_title("PCI Regression: Actual vs Predicted", fontsize=14, pad=15)
    ax.legend()
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    residuals = y_true - y_pred
    ax2.hist(residuals, bins=50, color="#55a868", edgecolor="white", alpha=0.8)
    ax2.axvline(0, color='red', linestyle='--', linewidth=1.5)
    ax2.set_xlabel("Residual (Actual - Predicted)", fontsize=12)
    ax2.set_ylabel("Frequency", fontsize=12)
    ax2.set_title("Residual Distribution", fontsize=14, pad=15)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [OK] Regression error plot -> {output_path}")


def train_sub_treatment(df: pd.DataFrame, target_col: str, model_path: str, le_path: str, use_gpu: bool = True):
    _print_sep(f"Sub-Target: {target_col}")
    df = df.copy()
    
    # We only train on rows that have valid features 
    df = ensure_required_columns(df, CLF_ALL_NUM + CLF_ALL_CAT)
    df = engineer_features(df)
    
    # HIERARCHICAL: Only train on rows where the sub-treatment actually exists!
    valid_rows = df[df[target_col].notnull()].copy()
    
    if len(valid_rows) == 0:
        print(f"  [SKIP] No valid rows for {target_col}")
        return

    y_raw = valid_rows[target_col].astype(str)
    
    class_counts = y_raw.value_counts()

    valid_classes = class_counts[class_counts > 1].index
    
    mask = y_raw.isin(valid_classes)
    valid_rows = valid_rows[mask]
    y_raw = y_raw[mask]
    
    X = valid_rows[CLF_ALL_NUM + CLF_ALL_CAT].copy()
    
    n_classes = y_raw.nunique()
    print(f"  Total samples: {len(X)}")
    print(f"  Class distribution:\n    {y_raw.value_counts().to_dict()}")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)
    
    # Calculate sample weights directly without pseudo-labels
    class_weights = compute_sample_weight("balanced", y_encoded)
    
    
    if n_classes == 1:
        print(f"  [SKIP] Only 1 class found for {target_col}, no need for ML model.")
        return

    X_ct, X_cv, y_ct, y_cv, sw_t, _ = train_test_split(
        X, y_encoded, class_weights,
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
    )
    
    clf_pipeline = build_classification_pipeline(
        use_gpu=use_gpu, n_classes=n_classes,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS
    )
    
    pp_c = clf_pipeline.named_steps["preprocess"]
    X_ct_pp = pp_c.fit_transform(X_ct)
    X_cv_pp = pp_c.transform(X_cv)

    model_clf = clf_pipeline.named_steps["model"]
    # Provide the categorical features indices to the LightGBM/CatBoost or just train normally
    model_clf.fit(X_ct_pp, y_ct, eval_set=[(X_cv_pp, y_cv)],
                  sample_weight=sw_t, verbose=False)

    y_pred = clf_pipeline.predict(X_cv)
    acc = accuracy_score(y_cv, y_pred)
    f1_m = f1_score(y_cv, y_pred, average="macro")

    print(f"  Accuracy       : {acc:.4f}")
    print(f"  Macro F1       : {f1_m:.4f}")

    joblib.dump(clf_pipeline, model_path)
    joblib.dump(le, le_path)
    print(f"  [OK] Saved -> {model_path}")




# ======================================================================
#  Main training function
# ======================================================================
def train_and_evaluate(csv_path: str, use_gpu: bool = True):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    df = load_data(csv_path)

    print(f"\n  Loaded CSV: {csv_path}")
    print(f"  Total rows: {len(df)}")

    # ====== TASK 1: PCI REGRESSION =====================================
    _print_sep("Task 1: PCI Regression")
    X_reg, y_reg = build_xy_regression(df)
    print(f"  Training samples: {len(X_reg)}")
    print(f"  PCI range: [{y_reg.min():.2f}, {y_reg.max():.2f}]")

    X_rt, X_rv, y_rt, y_rv = train_test_split(
        X_reg, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"  Train: {len(X_rt)}, Validation: {len(X_rv)}")

    reg_pipeline = build_regression_pipeline(
        use_gpu=use_gpu, early_stopping_rounds=EARLY_STOPPING_ROUNDS
    )
    pp_r = reg_pipeline.named_steps["preprocess"]
    X_rt_pp = pp_r.fit_transform(X_rt)
    X_rv_pp = pp_r.transform(X_rv)

    model_reg = reg_pipeline.named_steps["model"]
    model_reg.fit(X_rt_pp, y_rt, eval_set=[(X_rv_pp, y_rv)], verbose=False)

    y_pred_reg = reg_pipeline.predict(X_rv)
    r2 = r2_score(y_rv, y_pred_reg)
    mae = mean_absolute_error(y_rv, y_pred_reg)
    rmse = np.sqrt(mean_squared_error(y_rv, y_pred_reg))

    print(f"\n  -- PCI Regression Results --")
    print(f"  R2 Score : {r2:.4f}")
    print(f"  MAE      : {mae:.4f}")
    print(f"  RMSE     : {rmse:.4f}")

    _save_regression_error_plot(y_rv, y_pred_reg, PLOT_REGR_ERROR)
    joblib.dump(reg_pipeline, REG_MODEL_PATH)
    print(f"  [OK] Saved PCI Regressor -> {REG_MODEL_PATH}")

    # ====== TASK 2: TREATMENT CLASSIFICATION ===========================
    _print_sep("Task 2: Treatment Classification (with pseudo-labels)")
    X_clf, y_clf, base_weights = build_xy_classification(df, use_pseudo_labels=True)
    n_classes = y_clf.nunique()
    print(f"  Total training samples: {len(X_clf)}")
    print(f"  Number of classes: {n_classes}")
    print(f"  Class distribution:\n    {y_clf.value_counts().to_dict()}")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y_clf)

    X_ct, X_cv, y_ct, y_cv, w_ct, _ = train_test_split(
        X_clf, y_encoded, base_weights,
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
    )
    print(f"  Train: {len(X_ct)}, Validation: {len(X_cv)}")

    # Combine base weights with class-balanced weights
    class_weights = compute_sample_weight("balanced", y_ct)
    sw = w_ct * class_weights  # real labels get 1.0 * balanced, pseudo get 0.5 * balanced

    clf_pipeline = build_classification_pipeline(
        use_gpu=use_gpu, n_classes=n_classes,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS
    )
    pp_c = clf_pipeline.named_steps["preprocess"]
    X_ct_pp = pp_c.fit_transform(X_ct)
    X_cv_pp = pp_c.transform(X_cv)

    model_clf = clf_pipeline.named_steps["model"]
    model_clf.fit(X_ct_pp, y_ct, eval_set=[(X_cv_pp, y_cv)],
                  sample_weight=sw, verbose=False)

    y_pred = clf_pipeline.predict(X_cv)
    acc = accuracy_score(y_cv, y_pred)
    f1_w = f1_score(y_cv, y_pred, average="weighted")
    f1_m = f1_score(y_cv, y_pred, average="macro")

    print(f"\n  -- Treatment Classification Results --")
    print(f"  Accuracy       : {acc:.4f}")
    print(f"  Weighted F1    : {f1_w:.4f}")
    print(f"  Macro F1       : {f1_m:.4f}")
    print(classification_report(
        le.inverse_transform(y_cv), le.inverse_transform(y_pred)
    ))

    # Plots
    save_class_distribution(
        y_clf, os.path.join(PLOTS_DIR, "treatment_class_distribution.png")
    )
    save_confusion_matrix(
        le.inverse_transform(y_cv), le.inverse_transform(y_pred),
        le.classes_, PLOT_CONFUSION_MATRIX
    )
    save_feature_importance(clf_pipeline, PLOT_FEATURE_IMPORTANCE)

    # Save models
    joblib.dump(clf_pipeline, CLF_MODEL_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"  [OK] Saved Treatment Classifier -> {CLF_MODEL_PATH}")
    print(f"  [OK] Saved Label Encoder -> {LABEL_ENCODER_PATH}")

    # ====== TASK 3, 4, 5: SUB-TREATMENT CLASSIFICATION =================
    _print_sep("Task 3: Sub-Treatments Classification")
    df_mapped = map_columns(df) # Map columns for sub-treatments first
    
    # 3. Crack Sealing
    train_sub_treatment(df_mapped, CRACK_SEALING_TARGET, CRACK_SEALING_MODEL_PATH, CRACK_SEALING_LE_PATH, use_gpu)
    # 4. Renewal Minor Rehabilitation
    train_sub_treatment(df_mapped, RENEWAL_MINOR_REHABILITATION_TARGET, RENEWAL_MODEL_PATH, RENEWAL_LE_PATH, use_gpu)
    # 5. Structural Overlay
    train_sub_treatment(df_mapped, STRUCTURAL_OVERLAY_TARGET, OVERLAY_MODEL_PATH, OVERLAY_LE_PATH, use_gpu)

    _print_sep("Training Complete!")
    return clf_pipeline, reg_pipeline
