import json
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data_utils import load_dataset
from model_utils import train

def main():
    # 1) Load + split
    X, y, feature_names, target_names = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2) Scale (fit on train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # 3) Train
    w, b = train(X_train_scaled, y_train, lr=0.01, epochs=2000, print_every=200)

    # 4) Package everything into a JSON-serializable dict
    model_dict = {
        "model_type": "logistic_regression_from_scratch",
        "n_features": int(X_train_scaled.shape[1]),
        "w": w.tolist(),
        "b": float(b),
        "threshold": 0.5,
        "scaler": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist()
        },
        "feature_names": feature_names.tolist(),
        "target_names": target_names.tolist()
    }

    # 5) Save to disk
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(PROJECT_ROOT, "model.json")

    with open(MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(model_dict, f, indent=2)

    print("Saved model to", MODEL_PATH)


if __name__ == "__main__":
    main()