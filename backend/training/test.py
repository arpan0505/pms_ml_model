import sys
import os
import pandas as pd
import joblib

# Add both current and root directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(current_dir)
sys.path.append(root_dir)

from src.config import (
    REG_MODEL_PATH, CLF_MODEL_PATH, LABEL_ENCODER_PATH,
    REG_NUMERIC_FEATURES, REG_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES, CLF_CATEGORICAL_FEATURES,
    TREATMENT_TARGET, PCI_TARGET, COLUMN_ALIASES
)
from src.data_loader import (
    load_data, map_columns, engineer_features, ensure_required_columns,
    ENGINEERED_NUMERIC, ENGINEERED_CATEGORICAL
)

def run_test(input_csv):
    if not os.path.exists(input_csv):
        print(f"Error: File '{input_csv}' not found.")
        return

    print(f"\n--- Running Full Pipeline Prediction on: {input_csv} ---")
    df_raw = load_data(input_csv)
    df = map_columns(df_raw)
    
    # Feature lists
    reg_all = REG_NUMERIC_FEATURES + ENGINEERED_NUMERIC + REG_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
    clf_all = CLF_NUMERIC_FEATURES + ENGINEERED_NUMERIC + CLF_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL

    # Ensure all required features exist for both tasks
    df = ensure_required_columns(df, reg_all + clf_all)
    df = engineer_features(df)
    
    results_df = df_raw.copy()
    display_cols = []

    # Actual Data
    if PCI_TARGET in df.columns:
        results_df["Actual_PCI"] = df[PCI_TARGET]
        display_cols.append("Actual_PCI")
    
    if TREATMENT_TARGET in df.columns:
        results_df["Actual_Treatment"] = df[TREATMENT_TARGET]
        display_cols.append("Actual_Treatment")

    # 1. Predict PCI (Regression)
    if os.path.exists(REG_MODEL_PATH):
        reg_pipeline = joblib.load(REG_MODEL_PATH)
        X_reg = df[reg_all].copy()
        df["Predicted_PCI"] = reg_pipeline.predict(X_reg)
        results_df["Predicted_PCI"] = df["Predicted_PCI"]
        display_cols.append("Predicted_PCI")
        print("  [OK] Predicted PCI scores.")
    else:
        print(f"  [Warning] PCI. Regressor not found at {REG_MODEL_PATH}")

    # For treatment classifier, use actual PCI if available, else fallback to predicted PCI
    if "Predicted_PCI" in df.columns:
        df["pci_numeric"] = df["pci_numeric"].fillna(df["Predicted_PCI"])

    # 2. Predict Treatment (Classification)
    if os.path.exists(CLF_MODEL_PATH) and os.path.exists(LABEL_ENCODER_PATH):
        clf_pipeline = joblib.load(CLF_MODEL_PATH)
        le = joblib.load(LABEL_ENCODER_PATH)
        
        X_clf = df[clf_all].copy()
        y_pred_encoded = clf_pipeline.predict(X_clf)
        results_df["Predicted_Treatment"] = le.inverse_transform(y_pred_encoded)
        display_cols.append("Predicted_Treatment")
        
        y_proba = clf_pipeline.predict_proba(X_clf)
        results_df["Confidence"] = y_proba.max(axis=1)
        display_cols.append("Confidence")
        print("  [OK] Predicted maintenance treatments.")
    else:
        print(f"  [Error] Classifier model not found at {CLF_MODEL_PATH}")
        return

    # Reorder: Comparisons first, then everything else
    other_cols = [c for c in results_df.columns if c not in display_cols]
    final_df = results_df[display_cols + other_cols].copy()
    
    output_dir = os.path.join(root_dir, "test_results")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"results_{os.path.basename(input_csv)}")
    final_df.to_csv(output_path, index=False)
    print(f"\n--- Scorecard Generated: {output_path} ---")

    # Print a sample comparison to the console
    print("\n--- Side-by-Side Sample Comparison (First 15 Rows) ---")
    cols_to_print = [col for col in ["Actual_PCI", "Predicted_PCI", "Actual_Treatment", "Predicted_Treatment", "Confidence"] if col in final_df.columns]
    print(final_df[cols_to_print].head(15).to_string(index=False, float_format="{:.2f}".format))

    # Also show rows where Actual Treatment is NULL (to see Pseudo/Predicted effect)
    if "Actual_Treatment" in final_df.columns:
        null_treatments = final_df[final_df["Actual_Treatment"].isnull()]
        if not null_treatments.empty:
            print(f"\n--- Random Sample of Unlabeled Roads getting Predictions ({len(null_treatments)} total) ---")
            print(null_treatments[cols_to_print].sample(min(10, len(null_treatments)), random_state=42).to_string(index=False, float_format="{:.2f}".format))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test.py <csv_file>")
    else:
        run_test(sys.argv[1])
