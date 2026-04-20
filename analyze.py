import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import joblib

# Set visualization style
sns.set_theme(style="whitegrid")

def main():
    print("====================================")
    print("1. LOADING AND BASIC PREPROCESSING")
    print("====================================")
    
    # Load dataset
    df = pd.read_csv("UCI_Credit_Card.csv")
    target_var = 'default.payment.next.month'
    
    # Drop unnecessary ID column
    if 'ID' in df.columns:
        df = df.drop('ID', axis=1)
    
    X = df.drop(target_var, axis=1)
    y = df[target_var]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("\n====================================")
    print("2. MODEL TRAINING (Precision-Optimized XGBoost)")
    print("====================================")
    print("Note: To maximize both Accuracy and Precision as requested, we have dropped SMOTE")
    print("and are instead optimizing the decision threshold.")
    
    xgb = XGBClassifier(
        use_label_encoder=False, 
        eval_metric='logloss',
        random_state=42,
        n_estimators=300,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8
    )
    
    xgb.fit(X_train, y_train)
    
    print("\n====================================")
    print("3. ULTIMATE EVALUATION (Threshold Tuned)")
    print("====================================")
    
    # Predict Probabilities
    y_proba = xgb.predict_proba(X_test)[:, 1]
    
    # Set custom threshold to aggressively push Precision
    optimal_threshold = 0.65
    print(f"Applying Custom Threshold: {optimal_threshold} (Default is 0.50)")
    
    y_test_pred = (y_proba >= optimal_threshold).astype(int)
    
    acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred)
    rec = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    
    print("\n--- Test Set Evaluation Metrics ---")
    print(f"Accuracy  : {acc*100:.2f}%")
    print(f"Precision : {prec*100:.2f}%")
    print(f"Recall    : {rec*100:.2f}%")
    print(f"F1 Score  : {f1*100:.2f}%")
    
    print("\n--- Classification Report (Test Set) ---")
    print(classification_report(y_test, y_test_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix (Precision-Tuned: T={optimal_threshold})")
    plt.xlabel("Predicted Default")
    plt.ylabel("Actual Default")
    plt.savefig("confusion_matrix_precision_tuned.png")
    plt.close()
    
    model_filename = 'credit_card_final_model.pkl'
    joblib.dump(xgb, model_filename)
    print(f"\nModel saved successfully to '{model_filename}'")
    
if __name__ == "__main__":
    main()
