from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from src.config import (
    REG_NUMERIC_FEATURES, REG_CATEGORICAL_FEATURES,
    CLF_NUMERIC_FEATURES, CLF_CATEGORICAL_FEATURES,
)
from src.data_loader import ENGINEERED_NUMERIC, ENGINEERED_CATEGORICAL

def build_preprocessor(task: str) -> ColumnTransformer:
    """
    Build a ColumnTransformer for the given task.
    
    task = "regression"      → uses REG features  (no PCI input)
    task = "classification"  → uses CLF features  (includes PCI input)
    """
    if task == "classification":
        num_feats = CLF_NUMERIC_FEATURES + ENGINEERED_NUMERIC
        cat_feats = CLF_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
    else:
        num_feats = REG_NUMERIC_FEATURES + ENGINEERED_NUMERIC
        cat_feats = REG_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL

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
