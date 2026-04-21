import numpy as np
import pandas as pd
from typing import Tuple
from .config import COLUMN_ALIASES

def load_data(csv_path: str) -> pd.DataFrame:
    """Load the CSV and normalise missing values."""
    df = pd.read_csv(csv_path)
    df = df.replace({"": np.nan})
    return df

def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map aliases to standard names (case-insensitive)."""
    df = df.copy()
    existing_cols = {c.lower(): c for c in df.columns}
    
    for target_col, aliases in COLUMN_ALIASES.items():
        if target_col not in df.columns:
            for alias in [target_col] + aliases:
                # Check case-insensitive
                if alias.lower() in existing_cols:
                    df[target_col] = df[existing_cols[alias.lower()]]
                    break
    return df

def ensure_required_columns(df: pd.DataFrame, required_cols: list) -> pd.DataFrame:
    """Ensure all required features exist in the dataframe, adding 0s or 'missing' if completely missing."""
    df = df.copy()
    for col in required_cols:
        if col not in df.columns:
            if col in ["cway_type"]:
                df[col] = "missing"
            else:
                df[col] = 0.0
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering consistently (robust to missing columns)."""
    df = df.copy()
    
    # Ensure mandatory columns for engineering exist (at least as NaN)
    safe_cols = ["crack_area", "pothole_area", "ravelling_area", "st_ch", "ed_ch", "pcu", "cway_width", "shoulder_width_left", "shoulder_width_right"]
    for c in safe_cols:
        if c not in df.columns:
            df[c] = np.nan

    df["total_width"] = (
        df["cway_width"].fillna(0)
        + df["shoulder_width_left"].fillna(0)
        + df["shoulder_width_right"].fillna(0)
    )

    df["total_distress_area"] = (
        df["crack_area"].fillna(0)
        + df["pothole_area"].fillna(0)
        + df["ravelling_area"].fillna(0)
    )
    
    # Calculate section length safely
    df["section_length"] = (df["ed_ch"].fillna(0) - df["st_ch"].fillna(0)).clip(lower=0)
    
    # Avoid div by zero
    df["distress_density"] = df["total_distress_area"] / df["section_length"].replace(0, np.nan)
    df["distress_density"] = df["distress_density"].fillna(0)
    
    # Log transforms
    for col in ["crack_area", "pothole_area", "ravelling_area", "pcu", "crack_sealing_cost"]:
        if col in df.columns:
            df[f"{col}_log"] = np.log1p(df[col].fillna(0))
        else:
            df[f"{col}_log"] = 0.0

    if "pci_numeric" in df.columns:
        # Fill NaN PCI with 100 (assuming good if not logged) or let it be NaN
        # Here we just cut what we have
        df["pci_band"] = pd.cut(
            df["pci_numeric"].fillna(100),
            bins=[-1, 10, 25, 40, 55, 70, 85, 100],
            labels=["failed", "very_poor", "poor", "fair", "satisfactory", "good", "excellent"],
        ).astype(str)
    else:
        df["pci_band"] = "good" # Default fallback
    
    return df

# Features appended after engineering
ENGINEERED_NUMERIC = [
    "total_distress_area", "section_length", "distress_density",
    "crack_area_log", "pothole_area_log", "ravelling_area_log", "pcu_log",
    "total_width"
]
ENGINEERED_CATEGORICAL = []

# Functions for creating training sets have been moved to the training/ module.
