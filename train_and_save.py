import pickle
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer()
X = data.data
y = data.target
feature_names = data.feature_names

selected_indices = [0, 1, 2, 3, 4]
selected_features = feature_names[selected_indices]
X = X[:, selected_indices]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train_scaled, y_train)

accuracy = model.score(scaler.transform(X_test), y_test)
print(f"Model accuracy: {accuracy:.2f}")

with open("cancer_model.pkl", "wb") as f:
    pickle.dump({
        "model": model,
        "scaler": scaler,
        "features": selected_features.tolist()
    }, f)

print("Done! 'cancer_model.pkl' has been created.")
