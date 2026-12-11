import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType

from src.config import (
    DATA_PATH, FEATURES, TARGET, MODEL_DIR, PLOT_DIR, REPORT_DIR, RANDOM_STATE
)
from src.data_utils import load_dataset, split_features_target

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def build_candidates():
    # A compact, reproducible hyperparameter search; each candidate uses early stopping.
    return [
        {"max_depth": depth, "learning_rate": rate, "min_child_weight": child,
         "subsample": 0.9, "colsample_bytree": 0.9}
        for depth, rate, child in [
            (3, 0.05, 1), (4, 0.05, 1), (5, 0.05, 1),
            (3, 0.08, 3), (4, 0.08, 3), (5, 0.08, 3),
        ]
    ]

def main():
    for folder in (MODEL_DIR, PLOT_DIR, REPORT_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_PATH)
    X, y = split_features_target(df)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full, y_train_full, test_size=0.20, random_state=RANDOM_STATE
    )

    search_rows = []
    best_model, best_params, best_score = None, None, float("inf")

    for index, params in enumerate(build_candidates(), start=1):
        model = XGBRegressor(
            n_estimators=1200,
            objective="reg:squarederror",
            eval_metric="rmse",
            early_stopping_rounds=35,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
            **params,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_valid, y_valid)],
            verbose=False,
        )
        predictions = model.predict(X_valid)
        score = rmse(y_valid, predictions)
        row = {
            "candidate": index, **params,
            "best_iteration": int(model.best_iteration),
            "validation_rmse": score,
        }
        search_rows.append(row)
        print(f"Candidate {index}: validation RMSE = ${score:,.2f}")
        if score < best_score:
            best_score, best_model, best_params = score, model, params

    search_df = pd.DataFrame(search_rows).sort_values("validation_rmse")
    search_df.to_csv(REPORT_DIR / "hyperparameter_search.csv", index=False)

    # The winning candidate was fitted with the search-selected parameters and
    # early stopping. Evaluate only now on the untouched test partition.
    test_predictions = best_model.predict(X_test)
    metrics = {
        "dataset": "synthetic housing dataset",
        "rows": int(len(df)),
        "features": FEATURES,
        "selected_parameters": best_params,
        "best_iteration": int(best_model.best_iteration),
        "validation_rmse_usd": best_score,
        "test_rmse_usd": rmse(y_test, test_predictions),
        "test_mae_usd": float(mean_absolute_error(y_test, test_predictions)),
        "test_r2": float(r2_score(y_test, test_predictions)),
    }
    with open(REPORT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save native XGBoost model.
    native_path = MODEL_DIR / "housing_xgb.json"
    best_model.save_model(native_path)

    # Gain-based feature importance.
    booster = best_model.get_booster()
    raw_importance = booster.get_score(importance_type="gain")
    importance = pd.DataFrame({
        "feature": FEATURES,
        "gain": [float(raw_importance.get(f, 0.0)) for f in FEATURES],
    })
    total_gain = importance["gain"].sum()
    importance["importance"] = importance["gain"] / total_gain if total_gain else 0.0
    importance = importance.sort_values("importance", ascending=False)
    importance.to_csv(MODEL_DIR.parent / "feature_importance.csv", index=False)

    plt.figure(figsize=(10, 6))
    plot_df = importance.sort_values("importance")
    plt.barh(plot_df["feature"], plot_df["importance"])
    plt.xlabel("Normalized gain importance")
    plt.title("Housing Price Model — Feature Importance")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "feature_importance.png", dpi=160)
    plt.close()

    # Convert the fitted XGBoost booster to ONNX.
    initial_types = [("float_input", FloatTensorType([None, len(FEATURES)]))]
    onnx_model = convert_xgboost(
        booster, initial_types=initial_types, target_opset=15
    )
    onnx_path = MODEL_DIR / "housing_xgb.onnx"
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    # Verify that ONNX Runtime can load and execute the exported model.
    from src.validate_onnx import compare_predictions
    max_abs_error = compare_predictions(best_model, onnx_path, X_test.iloc[:100])
    metrics["onnx_max_abs_error_usd_first_100_test_rows"] = max_abs_error
    with open(REPORT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nTraining complete.")
    print(json.dumps(metrics, indent=2))
    print(f"ONNX model: {onnx_path}")
    print(f"Feature plot: {PLOT_DIR / 'feature_importance.png'}")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
