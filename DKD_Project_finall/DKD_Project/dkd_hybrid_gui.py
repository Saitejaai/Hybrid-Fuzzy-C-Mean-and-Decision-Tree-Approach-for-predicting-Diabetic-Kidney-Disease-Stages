# ===== DKD Stage Prediction GUI with Hybrid Fuzzy C-Means + Decision Tree =====

import tkinter as tk
from tkinter import messagebox
import pandas as pd
import numpy as np
import skfuzzy as fuzz
from sklearn.tree import DecisionTreeClassifier
import os

# ----------------- LOAD DATASET -----------------
#data = pd.read_csv("DKD_500patients_selected_parameters.csv")  # your CSV
base_path = os.path.dirname(__file__)
file_path = os.path.join(base_path, "DKD_500patients_selected_parameters.csv")

data = pd.read_csv(file_path)

# Encode categorical columns: Hypertension and SmokingStatus
data['Hypertension'] = data['Hypertension'].map({'Yes': 1, 'No': 0})
data['SmokingStatus'] = data['SmokingStatus'].map({'Smoker': 1, 'Non-Smoker': 0})

# Features for hybrid model
features = ['Age', 'BloodSugar_mg_dL', 'BloodPressure_mmHg',
            'Serum_Creatinine_mg_dL', 'Albumin_mg_g', 'HbA1c_percent',
            'BMI', 'UPCR_mg_g', 'Hypertension', 'SmokingStatus', 'eGFR']

X = data[features].values
y = data['DKD_Stage'].values

# ----------------- FUZZY C-MEANS -----------------
X_fcm = X.T  # transpose
cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
    X_fcm, c=5, m=2, error=0.005, maxiter=1000
)

# Cluster labels for hybrid
cluster_labels = np.argmax(u, axis=0)
X_hybrid = np.column_stack((X, cluster_labels))

# ----------------- DECISION TREE -----------------
dt = DecisionTreeClassifier(criterion="entropy")
dt.fit(X_hybrid, y)

# ----------------- GUI -----------------
root = tk.Tk()
root.title("DKD Hybrid FCM + Decision Tree Prediction")
root.geometry("950x800")
root.configure(bg="#F2F6F9")

title = tk.Label(root, text="DKD Stage Prediction (Hybrid FCM + Decision Tree)",
                 font=("Arial", 18, "bold"), bg="#F2F6F9", fg="#1B4F72")
title.pack(pady=15)

frame = tk.Frame(root, bg="#F2F6F9")
frame.pack(pady=10)

font_label = ("Arial", 11)
font_entry = ("Arial", 11)

# ----------------- INPUT VARIABLES -----------------
vars_dict = {}
fields = ['Age', 'BloodSugar', 'BloodPressure', 'Serum_Creatinine', 'Albumin', 
          'HbA1c', 'BMI', 'UPCR', 'Hypertension', 'SmokingStatus', 'eGFR']

for i, field in enumerate(fields):
    tk.Label(frame, text=field, font=font_label, bg="#F2F6F9").grid(row=i, column=0, sticky="w", pady=4)
    if field in ['Hypertension', 'SmokingStatus']:
        var = tk.StringVar(value="No" if field=="Hypertension" else "Non-Smoker")
        option = ["Yes", "No"] if field=="Hypertension" else ["Smoker", "Non-Smoker"]
        tk.OptionMenu(frame, var, *option).grid(row=i, column=1)
    else:
        var = tk.StringVar()
        tk.Entry(frame, textvariable=var, font=font_entry, width=25).grid(row=i, column=1)
    vars_dict[field] = var

# ----------------- PREDICTION FUNCTION -----------------
def predict_dkd():
    try:
        # Read user input
        user_input = []
        for field in fields:
            val = vars_dict[field].get()
            if field in ['Hypertension', 'SmokingStatus']:
                val = 1 if val in ["Yes", "Smoker"] else 0
            else:
                val = float(val)
            user_input.append(val)

        # Fuzzy C-Means prediction
        new_patient = np.array(user_input).reshape(-1,1)
        u_new, *_ = fuzz.cluster.cmeans_predict(
            new_patient, cntr, m=2, error=0.005, maxiter=1000
        )
        cluster_new = np.argmax(u_new, axis=0)
        final_input = np.array(user_input + [cluster_new[0]]).reshape(1,-1)

        # Decision Tree prediction
        stage = dt.predict(final_input)[0]

        # Determine risk based on simple rules
        reasons = []
        risk_score = 0
        sugar = float(vars_dict['BloodSugar'].get())
        bp = float(vars_dict['BloodPressure'].get())
        creat = float(vars_dict['Serum_Creatinine'].get())
        albumin = float(vars_dict['Albumin'].get())
        hba1c = float(vars_dict['HbA1c'].get())
        upcr = float(vars_dict['UPCR'].get())
        egfr = float(vars_dict['eGFR'].get())
        htn = 1 if vars_dict['Hypertension'].get() == "Yes" else 0
        smoker = 1 if vars_dict['SmokingStatus'].get() == "Smoker" else 0

        # Risk factors
        if sugar>180: risk_score+=2; reasons.append("High Blood Sugar")
        if bp>140: risk_score+=2; reasons.append("High Blood Pressure")
        if creat>1.5: risk_score+=2; reasons.append("High Creatinine")
        if albumin>300: risk_score+=2; reasons.append("High Albumin")
        if upcr>300: risk_score+=2; reasons.append("High UPCR")
        if hba1c>7: risk_score+=1; reasons.append("High HbA1c")
        if htn: risk_score+=1; reasons.append("History of Hypertension")
        if smoker: risk_score+=1; reasons.append("Smoking")

        # Risk Level
        if risk_score<=3:
            risk="Low Risk"
            explanation="Kidney function relatively stable. Monitor parameters regularly."
        elif risk_score<=6:
            risk="Moderate Risk"
            explanation="Some parameters abnormal. Follow doctor advice strictly."
        else:
            risk="High Risk"
            explanation="Multiple parameters abnormal. Immediate care required."

        # Closest Stage
        if stage<5: near_stage = stage+1
        else: near_stage = stage

        output = f"""
Predicted DKD Stage: {stage}
Risk Level: {risk}

Risk Explanation:
{explanation}

Patient is closer to Stage: {near_stage}

Reason(s):
{', '.join(reasons) if reasons else 'All parameters normal'}

Precautions:
Consult nephrologist, follow medications, maintain diet and control sugar & BP
"""
        result_label.config(text=output)
    except:
        messagebox.showerror("Input Error", "Please enter valid numeric values")

# ----------------- PREDICT BUTTON -----------------
tk.Button(root, text="Predict DKD Stage", font=("Arial",12,"bold"), bg="#2E86C1", fg="white",
          width=25, command=predict_dkd).pack(pady=15)

result_label = tk.Label(root, text="", font=("Arial",11), bg="#F2F6F9", justify="left")
result_label.pack(pady=10)

root.mainloop()

