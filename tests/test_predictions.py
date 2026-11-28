import numpy as np 
import pandas as pd
from pathlib import Path
import pytest
from sklearn.model_selection import train_test_split
from retainiq.train import build_logistic_pipeline

project_root = Path(__file__).resolve().parents[1]
data_path = project_root / "data" / "processed" / "telco_clean.csv"
df = pd.read_csv(data_path)
X = df.drop(columns=["Churn",'customerID'])   
y = df["Churn"] 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model=build_logistic_pipeline()
model.fit(X_train,y_train)

head=X_test.head(5)
probabilities=model.predict_proba(head)
predictions=model.predict(head)

def test_prediction_probability_shape():
    assert probabilities.shape == (5, 2)
def test_prediction_probabilities_are_valid():
    assert np.all(np.isin(predictions, [0, 1]))
    assert np.all(probabilities >= 0) and np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1)
def test_predictions_are_valid():
    assert len(predictions) == len(head)