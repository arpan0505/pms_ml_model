"""
Compare two training strategies:
  A) Labeled-only (2,815 rows)
  B) Labeled + PCI pseudo-labeled (up to ~7,889 rows)
"""

import sys, os
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(current_dir)
sys.path.append(root_dir)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    RANDOM_STATE, TEST_SIZE, EARLY_STOPPING_ROUNDS, CSV_PATH,
    CLF_NUMERIC_FEATURES, CLF_CATEGORICAL_FEATURES,
    PCI_TARGET, TREATMENT_TARGET,
)
from src.data_loader import (
    load_data, map_columns, engineer_features, ensure_required_columns,
    ENGINEERED_NUMERIC, ENGINEERED_CATEGORICAL,
)
from model_builder import build_classification_pipeline

CLF_ALL_NUM = CLF_NUMERIC_FEATURES + ENGINEERED_NUMERIC
CLF_ALL_CAT = CLF_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL


def pci_pseudo_label(pci):
    """Assign treatment based on PCI range (domain rules)."""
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


def train_and_score(X_train, y_train, X_val, y_val, sample_weights, le, use_gpu=False):
    """Train a classifier and return metrics."""
    n_classes = len(le.classes_)
    pipeline = build_classification_pipeline(
        use_gpu=use_gpu, n_classes=n_classes,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS
    )
    pp = pipeline.named_steps["preprocess"]
    X_t_pp = pp.fit_transform(X_train)
    X_v_pp = pp.transform(X_val)

    model = pipeline.named_steps["model"]
    model.fit(X_t_pp, y_train, eval_set=[(X_v_pp, y_val)],
              sample_weight=sample_weights, verbose=False)

    y_pred = pipeline.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    f1_w = f1_score(y_val, y_pred, average="weighted")
    f1_m = f1_score(y_val, y_pred, average="macro")
    report = classification_report(
        le.inverse_transform(y_val), le.inverse_transform(y_pred)
    )
    return acc, f1_w, f1_m, report, pipeline


def main():
    print("Loading data...")
    df = load_data(CSV_PATH)
    df = map_columns(df)
    df = ensure_required_columns(df, CLF_ALL_NUM + CLF_ALL_CAT)
    df = engineer_features(df)

    labeled = df[df[TREATMENT_TARGET].notnull() & df[PCI_TARGET].notnull()].copy()
    unlabeled = df[df[TREATMENT_TARGET].isnull() & df[PCI_TARGET].notnull()].copy()

    print(f"Labeled: {len(labeled)}, Unlabeled with PCI: {len(unlabeled)}")

    # ── Shared validation set (from labeled data only — fair comparison) ──
    le = LabelEncoder()
    le.fit(labeled[TREATMENT_TARGET])

    X_lab = labeled[CLF_ALL_NUM + CLF_ALL_CAT].copy()
    y_lab = le.transform(labeled[TREATMENT_TARGET])

    X_train_lab, X_val, y_train_lab, y_val = train_test_split(
        X_lab, y_lab, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y_lab
    )

    # ════════════════════════════════════════════════════════════════
    # APPROACH A: Labeled-only
    # ════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("  APPROACH A: Labeled-Only (2,815 rows)")
    print("="*60)
    sw_a = compute_sample_weight("balanced", y_train_lab)
    acc_a, f1w_a, f1m_a, report_a, _ = train_and_score(
        X_train_lab, y_train_lab, X_val, y_val, sw_a, le, use_gpu=False
    )
    print(f"  Accuracy    : {acc_a:.4f}")
    print(f"  Weighted F1 : {f1w_a:.4f}")
    print(f"  Macro F1    : {f1m_a:.4f}")
    print(report_a)

    # ════════════════════════════════════════════════════════════════
    # APPROACH B: Labeled + Pseudo-labeled
    # ════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("  APPROACH B: Labeled + PCI Pseudo-Labeled")
    print("="*60)

    # Create pseudo labels for unlabeled data
    unlabeled["pseudo_treatment"] = unlabeled[PCI_TARGET].apply(pci_pseudo_label)
    pseudo = unlabeled[unlabeled["pseudo_treatment"].notnull()].copy()
    # Only keep pseudo-labels that match known classes
    pseudo = pseudo[pseudo["pseudo_treatment"].isin(le.classes_)]

    X_pseudo = pseudo[CLF_ALL_NUM + CLF_ALL_CAT].copy()
    y_pseudo = le.transform(pseudo["pseudo_treatment"])

    print(f"  Pseudo-labeled rows added: {len(X_pseudo)}")
    print(f"  Pseudo-label distribution:")
    print(pseudo["pseudo_treatment"].value_counts().to_string())

    # Combine: real labeled train + pseudo-labeled
    X_train_b = pd.concat([X_train_lab, X_pseudo], ignore_index=True)
    y_train_b = np.concatenate([y_train_lab, y_pseudo])

    # Weights: real labels = balanced weight, pseudo labels = 0.5× balanced weight
    sw_real = compute_sample_weight("balanced", y_train_lab)
    sw_pseudo = compute_sample_weight("balanced", y_pseudo) * 0.5
    sw_b = np.concatenate([sw_real, sw_pseudo])

    print(f"  Total training rows: {len(X_train_b)} (real: {len(X_train_lab)}, pseudo: {len(X_pseudo)})")

    acc_b, f1w_b, f1m_b, report_b, _ = train_and_score(
        X_train_b, y_train_b, X_val, y_val, sw_b, le, use_gpu=False
    )
    print(f"  Accuracy    : {acc_b:.4f}")
    print(f"  Weighted F1 : {f1w_b:.4f}")
    print(f"  Macro F1    : {f1m_b:.4f}")
    print(report_b)

    # ════════════════════════════════════════════════════════════════
    # COMPARISON
    # ════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("  COMPARISON SUMMARY")
    print("="*60)
    print(f"{'Metric':<20s} {'A (Labeled)':<15s} {'B (+ Pseudo)':<15s} {'Diff':>10s}")
    print("-"*60)
    print(f"{'Accuracy':<20s} {acc_a:<15.4f} {acc_b:<15.4f} {acc_b-acc_a:>+10.4f}")
    print(f"{'Weighted F1':<20s} {f1w_a:<15.4f} {f1w_b:<15.4f} {f1w_b-f1w_a:>+10.4f}")
    print(f"{'Macro F1':<20s} {f1m_a:<15.4f} {f1m_b:<15.4f} {f1m_b-f1m_a:>+10.4f}")
    print(f"{'Training Rows':<20s} {len(X_train_lab):<15d} {len(X_train_b):<15d}")

    if f1w_b > f1w_a:
        print("\n  ✅ APPROACH B (pseudo-labeling) is BETTER")
    elif f1w_b == f1w_a:
        print("\n  ⚖️  Both approaches are EQUAL")
    else:
        print("\n  ❌ APPROACH A (labeled-only) is BETTER — pseudo-labels added noise")


if __name__ == "__main__":
    main()
