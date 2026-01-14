import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

def train_model():
    print("Starting model training...")
    
    data_path = "data/movies.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{data_path} not found.")

    df = pd.read_csv(data_path)
    
    # Feature Selection & Engineering
    # Target: Exitosa si vote_average > 8
    df['is_successful'] = (df['vote_average'] > 8).astype(int)
    
    from src.config import FEATURES
    features = FEATURES
    # Fill basic nulls for MVP stability
    df[features] = df[features].fillna(0)
    
    X = df[features]
    y = df['is_successful']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Save artifacts
    if not os.path.exists("artifacts"):
        os.makedirs("artifacts")
        
    joblib.dump(clf, "artifacts/model.pkl")
    
    # Save test data for evaluation step
    test_data = X_test.copy()
    test_data['is_successful'] = y_test
    test_data.to_csv("artifacts/test_data.csv", index=False)
    
    print("Model trained and artifacts saved to artifacts/")

if __name__ == "__main__":
    train_model()
