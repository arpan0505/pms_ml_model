import numpy as np
import pandas as pd
from typing import Tuple
from .config import (
    REG_NUMERIC_FEATURES, 
    REG_CATEGORICAL_FEATURES, 
    CLF_NUMERIC_FEATURES, 
    CLF_CATEGORICAL_FEATURES,
    PCI_TARGET, 
    TREATMENT_TARGET,
    COLUMN_ALIASES
)

def load_data(csv_path: str) -> pd.DataFrame:
    """Load the CSV and normalise missing values."""
    df = pd.read_csv(csv_path)
    df = df.replace({"": np.nan})
    return df

def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map aliases to standard names."""
    df = df.copy()
    for target_col, aliases in COLUMN_ALIASES.items():
        if target_col not in df.columns:
            for alias in aliases:
                if alias in df.columns:
                    df[target_col] = df[alias]
                    break
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering consistently."""
    df = df.copy()
    df["total_distress_area"] = (
        df["crack_area"].fillna(0)
        + df["pothole_area"].fillna(0)
        + df["ravelling_area"].fillna(0)
    )
    df["section_length"] = (df["ed_ch"] - df["st_ch"]).clip(lower=0)
    df["distress_density"] = df["total_distress_area"] / df["section_length"].replace(0, np.nan)
    df["distress_density"] = df["distress_density"].fillna(0)
    
    # Log transforms
    for col in ["crack_area", "pothole_area", "ravelling_area", "pcu", "crack_sealing_cost"]:
        if col in df.columns:
            df[f"{col}_log"] = np.log1p(df[col].fillna(0))

    if "pci_numeric" in df.columns:
        df["pci_band"] = pd.cut(
            df["pci_numeric"],
            bins=[-1, 10, 25, 40, 55, 70, 85, 100],
            labels=["failed", "very_poor", "poor", "fair", "satisfactory", "good", "excellent"],
        ).astype(str)
    
    return df

# Features appended after engineering
ENGINEERED_NUMERIC = ["total_distress_area", "section_length", "distress_density", "crack_area_log", "pothole_area_log", "pcu_log"]
ENGINEERED_CATEGORICAL = ["pci_band"]

def build_xy_regression(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    df = map_columns(df)
    df = engineer_features(df)
    df = df[df[PCI_TARGET].notnull()].copy()
    X = df[REG_NUMERIC_FEATURES + ["total_distress_area", "section_length", "distress_density", "crack_area_log", "pothole_area_log", "pcu_log"] + REG_CATEGORICAL_FEATURES].copy()
    y = df[PCI_TARGET].astype(float)
    return X, y

def build_xy_classification(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    df = map_columns(df)
    df = engineer_features(df)
    df = df[df[TREATMENT_TARGET].notnull() & df[PCI_TARGET].notnull()].copy()
    X = df[CLF_NUMERIC_FEATURES + ENGINEERED_NUMERIC + CLF_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL].copy()
    y = df[TREATMENT_TARGET].astype(str)
    return X, y
