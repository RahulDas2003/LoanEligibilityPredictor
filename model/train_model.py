# model/train_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pickle

# Load dataset
df = pd.read_csv("loan_data.csv")

# Handle missing numeric values
imputer = SimpleImputer(strategy='mean')
df[['Age', 'Income', 'CreditScore']] = imputer.fit_transform(df[['Age', 'Income', 'CreditScore']])

# Handle missing categorical values
df['Education'].fillna(df['Education'].mode()[0], inplace=True)
df['Employment'].fillna(df['Employment'].mode()[0], inplace=True)

# Encode categorical columns
le = LabelEncoder()
df['Education'] = le.fit_transform(df['Education'])     # Graduate = 1
df['Employment'] = le.fit_transform(df['Employment'])   # Employed = 0, etc.

# Define features and label
X = df[['Age', 'Income', 'Education', 'CreditScore', 'Employment']]
y = df['LoanApproved']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("ROC AUC Score:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

# Save model
with open("loan_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as 'loan_model.pkl'")
