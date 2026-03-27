# ===== DKD Hybrid FCM + Decision Tree Performance Analysis =====

import pandas as pd
import numpy as np
import skfuzzy as fuzz
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

# ----------------- Step 1: Load Dataset -----------------
#data = pd.read_csv("DKD_500patients_selected_parameters.csv")
base_path = os.path.dirname(__file__)
file_path = os.path.join(base_path, "DKD_500patients_selected_parameters.csv")

data = pd.read_csv(file_path)
# Encode categorical columns
data['Hypertension'] = data['Hypertension'].map({'Yes': 1, 'No': 0})
data['SmokingStatus'] = data['SmokingStatus'].map({'Smoker': 1, 'Non-Smoker': 0})

# Features and target
features = ['Age', 'BloodSugar_mg_dL', 'BloodPressure_mmHg',
            'Serum_Creatinine_mg_dL', 'Albumin_mg_g', 'HbA1c_percent',
            'BMI', 'UPCR_mg_g', 'Hypertension', 'SmokingStatus', 'eGFR']

X = data[features].values
y = data['DKD_Stage'].values

# ----------------- Step 2: Fuzzy C-Means -----------------
X_fcm = X.T  # transpose for skfuzzy

cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
    X_fcm, c=5, m=2, error=0.005, maxiter=1000
)

# Assign cluster labels
cluster_labels = np.argmax(u, axis=0)
X_hybrid = np.column_stack((X, cluster_labels))  # combine features + cluster

# ----------------- Step 3: Stratified Train-Test Split -----------------
X_train, X_test, y_train, y_test = train_test_split(
    X_hybrid, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------- Step 4: Train Decision Tree -----------------
dt = DecisionTreeClassifier(criterion="entropy")
dt.fit(X_train, y_train)

# ----------------- Step 5: Predict on Test Set -----------------
y_pred = dt.predict(X_test)

# ----------------- Step 6: Performance Metrics -----------------
accuracy = accuracy_score(y_test, y_pred)
print(f"Hybrid FCM + Decision Tree Accuracy: {accuracy*100:.2f}%\n")

print("Classification Report:")
print(classification_report(y_test, y_pred))

# ----------------- Step 7: Confusion Matrix -----------------
all_stages = [2, 3, 4, 5]  # all DKD stages
cm = confusion_matrix(y_test, y_pred, labels=all_stages)
print("Confusion Matrix:\n", cm)

# ----------------- Step 8: Confusion Matrix Heatmap -----------------
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=all_stages, yticklabels=all_stages)
plt.xlabel("Predicted DKD Stage")
plt.ylabel("Actual DKD Stage")
plt.title("Confusion Matrix - DKD Stage Prediction")
plt.savefig("DKD_confusion_matrix.png")  # saves heatmap in project folder
plt.show()

# ----------------- Step 9: Compare with Decision Tree Only -----------------
X_train_dt, X_test_dt, y_train_dt, y_test_dt = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
dt_only = DecisionTreeClassifier(criterion="entropy")
dt_only.fit(X_train_dt, y_train_dt)
y_pred_dt = dt_only.predict(X_test_dt)
accuracy_dt = accuracy_score(y_test_dt, y_pred_dt)
print(f"Decision Tree Only Accuracy: {accuracy_dt*100:.2f}%")

