#(load → split → scale → train → evaluate)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from data_utils import load_dataset
from model_utils import train, predict_prob, predict, log_loss, accuracy

def main():
    # 1) Load + split
    X, y, _, _ = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2) Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 3) Train
    w, b = train(X_train, y_train, lr=0.01, epochs=2000, print_every=200)

    # 4) Evaluate
    p_test = predict_prob(X_test, w, b)
    y_pred = predict(X_test, w, b, threshold=0.5)

    print("\nTEST RESULTS")
    print("Test log loss:", log_loss(y_test, p_test))
    print("Test accuracy:", accuracy(y_test, y_pred))

if __name__ == "__main__":
    main()