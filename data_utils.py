import pandas as pd
from src.config import DATA_PATH, FEATURES, TARGET

def load_dataset(path=DATA_PATH):
    df = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[required].isnull().any().any():
        raise ValueError("Dataset contains missing values in required columns.")
    if not all(pd.api.types.is_numeric_dtype(df[c]) for c in required):
        raise TypeError("All model features and target must be numeric.")
    if len(df) < 50:
        raise ValueError("Dataset must contain at least 50 rows.")
    return df

def split_features_target(df):
    return df[FEATURES].astype("float32"), df[TARGET].astype("float32")
