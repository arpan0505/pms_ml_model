from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor
from preprocessing import build_preprocessor
from src.config import RANDOM_STATE

def build_regression_pipeline(use_gpu: bool = True, early_stopping_rounds: int = None) -> Pipeline:
    preprocessor = build_preprocessor(task="regression")
    xgb_kwargs = dict(
        n_estimators=1000 if early_stopping_rounds else 300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=RANDOM_STATE,
    )
    if early_stopping_rounds:
        xgb_kwargs["early_stopping_rounds"] = early_stopping_rounds
    if use_gpu:
        xgb_kwargs["device"] = "cuda"
    
    return Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", XGBRegressor(**xgb_kwargs)),
    ])

def build_classification_pipeline(use_gpu: bool = True, n_classes: int = 7, early_stopping_rounds: int = None) -> Pipeline:
    preprocessor = build_preprocessor(task="classification")
    xgb_kwargs = dict(
        n_estimators=2000 if early_stopping_rounds else 300,
        learning_rate=0.03,
        max_depth=7,
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
    )
    if n_classes <= 2:
        xgb_kwargs["objective"] = "binary:logistic"
        xgb_kwargs["eval_metric"] = "logloss"
        del xgb_kwargs["num_class"]

    if early_stopping_rounds:
        xgb_kwargs["early_stopping_rounds"] = early_stopping_rounds
    if use_gpu:
        xgb_kwargs["device"] = "cuda"

    return Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", XGBClassifier(**xgb_kwargs)),
    ])
