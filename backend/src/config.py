# Configuration and Constants

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "traning_files", "meghalaya_data - 18-04-2026.csv")

# ──────────────────────────────────────────────────────────────────────
# Shared Numeric Features (used by BOTH PCI regression & Treatment clf)
# These are the raw distress / geometry columns available in the CSV.
# ──────────────────────────────────────────────────────────────────────
BASE_NUMERIC_FEATURES = [
    "crack_area",
    "pothole_area",
    "ravelling_area",
    "rutting_depth",
    "iri",
    "patching_area",
    "shoulder_width_left",
    "shoulder_width_right",
    "cway_width",
    "edge_break_length",
    "scaling_area",
]

BASE_CATEGORICAL_FEATURES = [
    "cway_type"
]

# ──────────────────────────────────────────────────────────────────────
# PCI Regression  –  predict PCI from distress features only
#   (PCI itself must NOT be an input here; that would be circular)
# ──────────────────────────────────────────────────────────────────────
REG_NUMERIC_FEATURES = BASE_NUMERIC_FEATURES.copy()
REG_CATEGORICAL_FEATURES = BASE_CATEGORICAL_FEATURES.copy()

# ──────────────────────────────────────────────────────────────────────
# Treatment Classification  –  predict treatment from distress + PCI
#   PCI is a strong predictor of treatment, so we include it as input.
# ──────────────────────────────────────────────────────────────────────
CLF_NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ["pci_numeric"]
CLF_CATEGORICAL_FEATURES = BASE_CATEGORICAL_FEATURES.copy()

# ──────────────────────────────────────────────────────────────────────
# Targets
# ──────────────────────────────────────────────────────────────────────
PCI_TARGET = "pci_numeric"
TREATMENT_TARGET = "treatment"
CRACK_SEALING_TARGET = "crack_sealing"
RENEWAL_MINOR_REHABILITATION_TARGET = "renewal_minor_rehabilitation"
STRUCTURAL_OVERLAY_TARGET = "structural_overlay"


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
    "crack_sealing": ["rhspms_crack_sealing"],
    "renewal_minor_rehabilitation": ["rhspms_renewal_minor_rehabilitation"],
    "structural_overlay": ["rhspms_structural_overlay"],
    "rutting_depth": ["rut_depth", "rhspms_rutting_depth"],
    "pcu": ["aadt"],                     # Maps AADT to PCU
    "cway_width": ["width"],             # Maps width to carriageway width
}

# -- Output paths -------------------------------------------------------
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots")

REG_MODEL_PATH = os.path.join(OUTPUT_DIR, "pci_regressor_new.joblib")
CLF_MODEL_PATH = os.path.join(OUTPUT_DIR, "treatment_classifier_new.joblib")
LABEL_ENCODER_PATH = os.path.join(OUTPUT_DIR, "treatment_label_encoder_new.joblib")

CRACK_SEALING_MODEL_PATH = os.path.join(OUTPUT_DIR, "crack_sealing_classifier.joblib")
CRACK_SEALING_LE_PATH = os.path.join(OUTPUT_DIR, "crack_sealing_le.joblib")

RENEWAL_MODEL_PATH = os.path.join(OUTPUT_DIR, "renewal_classifier.joblib")
RENEWAL_LE_PATH = os.path.join(OUTPUT_DIR, "renewal_le.joblib")

OVERLAY_MODEL_PATH = os.path.join(OUTPUT_DIR, "overlay_classifier.joblib")
OVERLAY_LE_PATH = os.path.join(OUTPUT_DIR, "overlay_le.joblib")


PLOT_CONFUSION_MATRIX = os.path.join(PLOTS_DIR, "confusion_matrix_new.png")
PLOT_FEATURE_IMPORTANCE = os.path.join(PLOTS_DIR, "feature_importance_new.png")
PLOT_REGR_ERROR = os.path.join(PLOTS_DIR, "pci_regression_error_new.png")
