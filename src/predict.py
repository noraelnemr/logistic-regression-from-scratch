import json
import numpy as np
import argparse

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def scale_with_saved_params(X, mean, scale):
    return (X - mean) / scale

def main():
    parser = argparse.ArgumentParser(description="Predict using saved logistic regression model.json")
    parser.add_argument("--model", type=str, default="model.json", help="Path to model.json")
    parser.add_argument(
        "--x",
        type=float,
        nargs="+",
        required=True,
        help="Feature values (must provide exactly n_features numbers)"
    )
    args = parser.parse_args()

    # 1) Load saved model
    with open(args.model, "r", encoding="utf-8") as f:
        model = json.load(f)

    w = np.array(model["w"], dtype=float)              # (n_features,)
    b = float(model["b"])                              # scalar
    threshold = float(model.get("threshold", 0.5))

    mean = np.array(model["scaler"]["mean"], dtype=float)
    scale = np.array(model["scaler"]["scale"], dtype=float)

    n_features = int(model["n_features"])

    # 2) Read input features
    x = np.array(args.x, dtype=float)

    if x.shape[0] != n_features:
        raise ValueError(
            f"You provided {x.shape[0]} features, but model expects {n_features}. "
            f"Tip: this dataset expects exactly {n_features} numbers."
        )

    # 3) Scale using saved scaler params
    x_scaled = scale_with_saved_params(x, mean, scale)

    # 4) Predict
    z = float(x_scaled @ w + b)
    p = float(sigmoid(z))
    y_pred = int(p >= threshold)

    # 5) Print result nicely
    print("Probability (class 1):", p)
    print("Predicted class:", y_pred)

    # Optional: show human-readable names if included
    if "target_names" in model:
        target_names = model["target_names"]
        print("Predicted label:", target_names[y_pred])

if __name__ == "__main__":
    main()