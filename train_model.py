import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Define constants
DATASET_PATH = "Crop_recommendation.csv"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "crop_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
ACCURACY_PATH = os.path.join(MODEL_DIR, "accuracy.txt")

def main():
    print("--- STEP 1: Loading Dataset ---")
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset file '{DATASET_PATH}' not found. Please run generate_dataset.py first.")
        
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset loaded successfully. Shape: {df.shape}")

    print("\n--- STEP 2: Preprocessing ---")
    # Identify numeric columns for median imputation
    numeric_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    # Check and report missing values before handling
    missing_count = df[numeric_cols].isnull().sum().sum()
    print(f"Total missing values found: {missing_count}")
    
    # Handle missing values: Fill numeric columns with their respective column medians
    for col in numeric_cols:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        
    print("Missing values imputed using column medians.")

    # Remove duplicate rows
    initial_rows = len(df)
    df = df.drop_duplicates()
    removed_duplicates = initial_rows - len(df)
    print(f"Removed duplicate rows: {removed_duplicates}")
    print(f"Cleaned dataset shape: {df.shape}")

    # Separate features and target label
    X = df[numeric_cols]
    y = df['label']

    # Encode the crop label column with LabelEncoder
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    print(f"Target crop labels encoded. Total unique classes: {len(label_encoder.classes_)}")

    # Scale numeric features with StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Numeric features scaled using StandardScaler.")

    print("\n--- STEP 3: Train/Test Split & Model Training ---")
    # Split data 80/20 with train_test_split (stratify by label to ensure balanced class representation)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.20, stratify=y_encoded, random_state=42
    )
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")

    # Train a RandomForestClassifier (n_estimators=200, random_state=42)
    print("Training RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    print("Model training complete.")

    # Evaluate the trained model on test data
    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    print("\n--- MODEL EVALUATION ---")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print("\nClassification Report:")
    # Using label encoder classes as target names to get a readable report
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    print("\n--- STEP 4: Saving Artifacts ---")
    # Ensure the model directory exists
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Save the trained model, scaler, and label encoder using joblib
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    print(f"Saved model artifacts to folder '{MODEL_DIR}/':")
    print(f"  - Model: {MODEL_PATH}")
    print(f"  - Scaler: {SCALER_PATH}")
    print(f"  - Label Encoder: {ENCODER_PATH}")

    # Save the accuracy value to a text file for the Streamlit app to display
    with open(ACCURACY_PATH, "w") as f:
        f.write(f"{test_accuracy * 100:.2f}")
    print(f"Saved accuracy value ({test_accuracy * 100:.2f}%) to {ACCURACY_PATH}")
    print("\nTraining workflow completed successfully!")

if __name__ == "__main__":
    main()
