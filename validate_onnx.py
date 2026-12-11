import argparse
import numpy as np
import pandas as pd
import onnxruntime as ort

from src.config import FEATURES, MODEL_DIR
from src.data_utils import load_dataset

def compare_predictions(xgb_model, onnx_path, X):
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_predictions = session.run(None, {input_name: X[FEATURES].to_numpy(dtype=np.float32)})[0]
    xgb_predictions = xgb_model.predict(X)
    return float(np.max(np.abs(np.asarray(onnx_predictions).reshape(-1) - xgb_predictions)))

def main():
    parser = argparse.ArgumentParser(description="Validate exported ONNX model.")
    parser.add_argument("--rows", type=int, default=100)
    args = parser.parse_args()
    import xgboost as xgb
    model = xgb.XGBRegressor()
    model.load_model(MODEL_DIR / "housing_xgb.json")
    df = load_dataset()
    X = df[FEATURES].iloc[:max(1, args.rows)].astype("float32")
    error = compare_predictions(model, MODEL_DIR / "housing_xgb.onnx", X)
    print(f"Maximum absolute prediction difference: {error:.6f} USD")
    if error > 1.0:
        raise SystemExit("ONNX and XGBoost predictions differ by more than $1.")

if __name__ == "__main__":
    main()
