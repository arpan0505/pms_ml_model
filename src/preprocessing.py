from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from .config import (
    REG_NUMERIC_FEATURES, REG_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES, CLF_CATEGORICAL_FEATURES
)
from .data_loader import ENGINEERED_NUMERIC, ENGINEERED_CATEGORICAL

def build_preprocessor(task: str) -> ColumnTransformer:
    if task == "regression":
        num_feats = REG_NUMERIC_FEATURES + ["total_distress_area", "section_length", "distress_density", "crack_area_log", "pothole_area_log", "pcu_log"]
        cat_feats = REG_CATEGORICAL_FEATURES
    else:
        num_feats = CLF_NUMERIC_FEATURES + ENGINEERED_NUMERIC
        cat_feats = CLF_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, num_feats),
        ("cat", categorical_transformer, cat_feats),
    ], remainder="drop")
