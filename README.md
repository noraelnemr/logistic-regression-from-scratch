# Logistic Regression From Scratch (Gradient Descent + Log Loss)

This repo implements **binary logistic regression from scratch** using:
- **Sigmoid** for probabilities  
- **Log loss (binary cross-entropy)** as the cost function  
- **Gradient Descent** to learn weights (`w`) and bias (`b`)  
- **StandardScaler** (fit on training set only) for stable optimization  

Dataset: `sklearn.datasets.load_breast_cancer` (binary classification).

---

## Project Structure


src/
init.py # makes src a package (recommended)
data_utils.py # dataset loader
model_utils.py # sigmoid, forward pass, log loss, gradients, train, predict
data_inspection.py # inspect dataset (shape, class balance, missing values)
evaluate.py # train + evaluate on test set
save_model.py # train + save model.json (weights + scaler params)
predict.py # load model.json + predict on new input

requirements.txt
README.md
model.json # generated artifact (location may vary)


---

## Setup

Create/activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
1 Inspect the Dataset
py -m src.data_inspection
2 Train + Evaluate

Trains using Gradient Descent and prints test metrics:

py -m src.evaluate
Expected rough ranges (varies slightly):

Test Accuracy: ~0.94 to 0.99
Test Log Loss: ~0.05 to 0.25

3 Train + Save Model

Saves model.json containing:
weights w, bias b
threshold
scaler mean/std
feature names + target names

py -m src.save_model
4 Predict Using Saved Model

You must provide exactly 30 features in the correct order.
Example (dummy input just to test the script runs):

py -m src.predict --model src/model.json --x 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0

The script prints:
Probability of class 1
Predicted class (0/1)
Predicted label name (if included in model.json)

### Two quick notes
- Make sure you have `src/__init__.py` (double underscore). In your text you wrote `init.py` — it must be `__init__.py`.
- Your predict example should include 30 zeros (you already did that in this corrected version).

If you want, paste your `.gitignore` next and I’ll adjust it to match whether you want to commit `mo