import os
import joblib
import numpy as np
import pandas as pd
from .config import (
    CLF_MODEL_PATH, LABEL_ENCODER_PATH, REG_MODEL_PATH,
    CRACK_SEALING_MODEL_PATH, CRACK_SEALING_LE_PATH,
    RENEWAL_MODEL_PATH, RENEWAL_LE_PATH,
    OVERLAY_MODEL_PATH, OVERLAY_LE_PATH,
    REG_NUMERIC_FEATURES, REG_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES, CLF_CATEGORICAL_FEATURES,
)
from .data_loader import (
    load_data, map_columns, engineer_features, ensure_required_columns,
    ENGINEERED_NUMERIC, ENGINEERED_CATEGORICAL,
)


def predict_for_new_csv(input_csv_path, output_csv_path="output_with_preds.csv"):
    df = load_data(input_csv_path)
    df = map_columns(df)

    # Build the full feature lists per task
    reg_all = REG_NUMERIC_FEATURES + ENGINEERED_NUMERIC + REG_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
    clf_all = CLF_NUMERIC_FEATURES + ENGINEERED_NUMERIC + CLF_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL

    # Ensure all columns exist before engineering
    df = ensure_required_columns(df, reg_all + clf_all)
    df = engineer_features(df)

    # ── 1.  Predict PCI (Regression) ──────────────────────────────
    if os.path.exists(REG_MODEL_PATH):
        reg = joblib.load(REG_MODEL_PATH)
        X_reg = df[reg_all].copy()
        df["predicted_pci"] = reg.predict(X_reg)
        print(f"  [OK] PCI predictions generated ({len(df)} rows)")
    else:
        print(f"  [SKIP] PCI Regressor not found at {REG_MODEL_PATH}")

    # ── 2.  Predict Treatment (Classification) ────────────────────
    #   For rows where pci_numeric is null, use predicted_pci instead
    if os.path.exists(CLF_MODEL_PATH) and os.path.exists(LABEL_ENCODER_PATH):
        clf = joblib.load(CLF_MODEL_PATH)
        le = joblib.load(LABEL_ENCODER_PATH)

        # Fill missing pci_numeric with the predicted PCI (if available)
        if "predicted_pci" in df.columns:
            df["pci_numeric"] = df["pci_numeric"].fillna(df["predicted_pci"])

        X_clf = df[clf_all].copy()
        y_pred = clf.predict(X_clf)
        df["predicted_treatment"] = le.inverse_transform(y_pred)
        print(f"  [OK] Treatment predictions generated ({len(df)} rows)")
    else:
        print(f"  [SKIP] Treatment Classifier or Label Encoder not found.")

    # ── 3.  Predict Sub-Treatments ────────────────────────
    sub_tasks = [
        ("predicted_crack_sealing", CRACK_SEALING_MODEL_PATH, CRACK_SEALING_LE_PATH),
        ("predicted_renewal", RENEWAL_MODEL_PATH, RENEWAL_LE_PATH),
        ("predicted_overlay", OVERLAY_MODEL_PATH, OVERLAY_LE_PATH)
    ]
    for col_name, model_path, le_path in sub_tasks:
        if os.path.exists(model_path) and os.path.exists(le_path):
            sub_clf = joblib.load(model_path)
            sub_le = joblib.load(le_path)
            y_sub_pred = sub_clf.predict(X_clf) # using the same features
            df[col_name] = sub_le.inverse_transform(y_sub_pred)
            # Optional: Clean up "None" values
            df[col_name] = df[col_name].replace("None", np.nan)
            print(f"  [OK] {col_name} predictions generated.")
        else:
            print(f"  [SKIP] Sub-treatment {col_name} models not found.")

    df.to_csv(output_csv_path, index=False)
    print(f"  [OK] Saved predictions to {output_csv_path}")
