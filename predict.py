import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import onnxruntime as ort
from src.config import FEATURES, MODEL_DIR

def main():
    parser = argparse.ArgumentParser(description="Predict housing prices with ONNX.")
    parser.add_argument("--input", required=True, help="CSV containing the model feature columns.")
    parser.add_argument("--output", default="outputs/predictions.csv", help="Output CSV path.")
    parser.add_argument("--model", default=str(MODEL_DIR / "housing_xgb.onnx"))
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    data = pd.read_csv(input_path)
    missing = [col for col in FEATURES if col not in data.columns]
    if missing:
        raise ValueError(f"Input CSV is missing feature columns: {missing}")
    if data[FEATURES].isnull().any().any():
        raise ValueError("Input CSV contains missing feature values.")

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    predictions = session.run(
        None, {input_name: data[FEATURES].to_numpy(dtype=np.float32)}
    )[0].reshape(-1)
    result = data.copy()
    result["predicted_price_usd"] = np.round(predictions, 2)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"Saved {len(result)} predictions to {output_path}")

if __name__ == "__main__":
    main()
