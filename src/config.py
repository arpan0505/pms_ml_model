# Configuration and Constants

import os

CSV_PATH = "output_pci_filtered.csv"   # path to your dataset

# ──────────────────────────────────────────────────────────────────────
# Features for PCI REGRESSION (Predicting PCI Condition Score)
# We EXCLUDE pci_numeric here because it's the target.
# ──────────────────────────────────────────────────────────────────────
REG_NUMERIC_FEATURES = [
    "crack_area",
    "pothole_area",
    "ravelling_area",
    "shoulder_width",
    "cvd",
    "cway_width",
    "edge_break_length",
    "pcu",
    "drainage_length_left",
    "drainage_length_right",
    "crack_sealing_cost",
]

REG_CATEGORICAL_FEATURES = [
    "shoulder_condition",
    "cway_type",
    "lane",
]

# ──────────────────────────────────────────────────────────────────────
# Features for TREATMENT CLASSIFICATION
# We INCLUDE pci_numeric here as it's a critical predictor for treatment.
# ──────────────────────────────────────────────────────────────────────
CLF_NUMERIC_FEATURES = ["pci_numeric"] + REG_NUMERIC_FEATURES
CLF_CATEGORICAL_FEATURES = REG_CATEGORICAL_FEATURES

# ──────────────────────────────────────────────────────────────────────
# Targets
# ──────────────────────────────────────────────────────────────────────
PCI_TARGET = "pci_numeric"
TREATMENT_TARGET = "treatment"

# ──────────────────────────────────────────────────────────────────────
# Training parameters
# ──────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
EARLY_STOPPING_ROUNDS = 30

# -- Column Aliases -----------------------------------------------------
COLUMN_ALIASES = {
    "pci_numeric": ["pci", "rhspms_pci", "PCI", "pci_score"],
    "crack_sealing_cost": ["rhspms_crack_sealing_cost", "crack_cost"],
    "treatment": ["rhspms_treatment", "Actual_Treatment"],
}

# -- Output paths -------------------------------------------------------
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots")

REG_MODEL_PATH = os.path.join(OUTPUT_DIR, "pci_regressor.joblib")
CLF_MODEL_PATH = os.path.join(OUTPUT_DIR, "treatment_classifier.joblib")
LABEL_ENCODER_PATH = os.path.join(OUTPUT_DIR, "treatment_label_encoder.joblib")

PLOT_CONFUSION_MATRIX = os.path.join(PLOTS_DIR, "confusion_matrix.png")
PLOT_FEATURE_IMPORTANCE = os.path.join(PLOTS_DIR, "feature_importance.png")
PLOT_REGR_ERROR = os.path.join(PLOTS_DIR, "pci_regression_error.png")
