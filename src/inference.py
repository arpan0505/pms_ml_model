import os
import joblib
import pandas as pd
from .config import CLF_MODEL_PATH, LABEL_ENCODER_PATH, REG_MODEL_PATH
from .data_loader import load_data, map_columns, engineer_features

def predict_for_new_csv(input_csv_path, output_csv_path="output_with_preds.csv"):
    df = load_data(input_csv_path)
    df = map_columns(df)
    df = engineer_features(df)
    
    # Predict PCI if model exists
    if os.path.exists(REG_MODEL_PATH):
        reg = joblib.load(REG_MODEL_PATH)
        df["predicted_pci"] = reg.predict(df)
        if "pci_numeric" not in df.columns or df["pci_numeric"].isnull().all():
            df["pci_numeric"] = df["predicted_pci"]
            # RE-ENGINEER BAND with predicted PCI
            df["pci_band"] = pd.cut(
                df["pci_numeric"],
                bins=[-1, 10, 25, 40, 55, 70, 85, 100],
                labels=["failed", "very_poor", "poor", "fair", "satisfactory", "good", "excellent"],
            ).astype(str)

    # Predict Treatment
    clf = joblib.load(CLF_MODEL_PATH)
    le = joblib.load(LABEL_ENCODER_PATH)
    
    y_pred = clf.predict(df)
    df["predicted_treatment"] = le.inverse_transform(y_pred)
    
    df.to_csv(output_csv_path, index=False)
    print(f"Saved predictions to {output_csv_path}")
