import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# Replace this synthetic dataset with your real labeled soil test CSV when ready:
# columns: nitrogen, phosphorus, potassium, ph, moisture, organic_matter, deficiency_label
# labels: 0 = Balanced / No Major Deficiency, 1 = Nitrogen Deficient,
#         2 = Phosphorus / Acid-Alkaline Stress, 3 = Potassium & Organic Matter Low
rng = np.random.default_rng(42)
n_samples = 600

df = pd.DataFrame({
    "nitrogen": rng.uniform(40, 420, n_samples),
    "phosphorus": rng.uniform(5, 80, n_samples),
    "potassium": rng.uniform(40, 400, n_samples),
    "ph": rng.uniform(4.8, 8.8, n_samples),
    "moisture": rng.uniform(10, 65, n_samples),
    "organic_matter": rng.uniform(0.3, 4.5, n_samples),
})

labels = []
for _, row in df.iterrows():
    if row["nitrogen"] < 140:
        labels.append(1)
    elif row["phosphorus"] < 15 or row["ph"] < 5.5 or row["ph"] > 8.2:
        labels.append(2)
    elif row["potassium"] < 110 or row["organic_matter"] < 1.0:
        labels.append(3)
    else:
        labels.append(0)

df["deficiency_label"] = labels

X = df[["nitrogen", "phosphorus", "potassium", "ph", "moisture", "organic_matter"]]
y = df["deficiency_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = XGBClassifier(
    n_estimators=120,
    max_depth=4,
    learning_rate=0.08,
    eval_metric="mlogloss",
    random_state=42,
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
print(f"Gradient-Boosted Validation Accuracy: {accuracy_score(y_test, preds):.3f}")

joblib.dump({"model": model, "feature_names": list(X.columns)}, "gb_deficiency_model.pkl")
print("Saved gb_deficiency_model.pkl")