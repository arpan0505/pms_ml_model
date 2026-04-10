import sys
import os
import pandas as pd
import joblib

# Add the current directory to sys.path to allow imports from src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    REG_NUMERIC_FEATURES, REG_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES, CLF_CATEGORICAL_FEATURES,
    REG_MODEL_PATH, CLF_MODEL_PATH, LABEL_ENCODER_PATH,
    TREATMENT_TARGET, PCI_TARGET, COLUMN_ALIASES
)
from src.data_loader import load_data, engineer_features, map_columns

def run_test(input_csv):
    if not os.path.exists(input_csv):
        print(f"Error: File '{input_csv}' not found.")
        return

    print(f"\n--- Running Dual Prediction on: {input_csv} ---")
    df_raw = load_data(input_csv)
    df = map_columns(df_raw)
    df = engineer_features(df)
    
    # 1. Predict PCI (Regression)
    if os.path.exists(REG_MODEL_PATH):
        reg_pipeline = joblib.load(REG_MODEL_PATH)
        df["predicted_pci"] = reg_pipeline.predict(df)
        print("  [OK] Predicted PCI condition scores.")
    else:
        print("  [Warning] PCI Regressor not found.")

    # 2. Predict Treatment (Classification)
    if os.path.exists(CLF_MODEL_PATH):
        clf_pipeline = joblib.load(CLF_MODEL_PATH)
        le = joblib.load(LABEL_ENCODER_PATH)
        
        # Use predicted_pci if pci_numeric is missing from inputs
        if "pci_numeric" not in df.columns or df["pci_numeric"].isnull().all():
            print("  [Note] Using Predicted PCI as input for Treatment model.")
            df["pci_numeric"] = df["predicted_pci"]
            # Re-engineer band based on predicted PCI
            df["pci_band"] = pd.cut(
                df["pci_numeric"],
                bins=[-1, 10, 25, 40, 55, 70, 85, 100],
                labels=["failed", "very_poor", "poor", "fair", "satisfactory", "good", "excellent"],
            ).astype(str)

        y_pred_encoded = clf_pipeline.predict(df)
        df["predicted_treatment"] = le.inverse_transform(y_pred_encoded)
        
        y_proba = clf_pipeline.predict_proba(df)
        df["prediction_confidence"] = y_proba.max(axis=1)
        print("  [OK] Predicted maintenance treatments.")

    # 3. Final Output (Side-by-Side Scorecard)
    results_df = df_raw.copy()
    
    display_cols = []
    
    # PCI Comparison
    if PCI_TARGET in df.columns:
        results_df["Actual_PCI"] = df[PCI_TARGET]
        display_cols.append("Actual_PCI")
    if "predicted_pci" in df.columns:
        results_df["Predicted_PCI"] = df["predicted_pci"]
        display_cols.append("Predicted_PCI")
        
    # Treatment Comparison
    if TREATMENT_TARGET in df.columns:
        results_df["Actual_Treatment"] = df[TREATMENT_TARGET]
        display_cols.append("Actual_Treatment")
    if "predicted_treatment" in df.columns:
        results_df["Predicted_Treatment"] = df["predicted_treatment"]
        display_cols.append("Predicted_Treatment")
        results_df["Confidence"] = df["prediction_confidence"]
        display_cols.append("Confidence")

    # Reorder: Comparisons first, then everything else
    other_cols = [c for c in results_df.columns if c not in display_cols]
    final_df = results_df[display_cols + other_cols].copy()
    
    output_path = f"results_{os.path.basename(input_csv)}"
    final_df.to_csv(output_path, index=False)
    print(f"\n--- Scorecard Generated: {output_path} ---")
    print(f"Columns added: {display_cols}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_new_data.py <csv_file>")
    else:
        run_test(sys.argv[1])
