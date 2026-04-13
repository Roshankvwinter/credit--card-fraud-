import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_models():
    """
    Train Logistic Regression and KNN models for fraud detection
    """
    # Load the data
    df = pd.read_csv('credit_card_data.csv')
    
    # Prepare features and target
    X = df.drop('fraud', axis=1)
    y = df['fraud']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
    print(f"Fraud in training: {y_train.sum()}")
    print(f"Fraud in testing: {y_test.sum()}")
    print("\n" + "="*50 + "\n")
    
    # Train Logistic Regression
    print("Training Logistic Regression Model...")
    lr_model = LogisticRegression(
        class_weight='balanced',
        random_state=42,
        max_iter=1000
    )
    lr_model.fit(X_train, y_train)
    
    # Make predictions
    lr_pred = lr_model.predict(X_test)
    lr_proba = lr_model.predict_proba(X_test)[:, 1]
    
    # Evaluate Logistic Regression
    print("\nLogistic Regression Results:")
    print(f"Accuracy: {accuracy_score(y_test, lr_pred):.4f}")
    print(f"Precision: {precision_score(y_test, lr_pred):.4f}")
    print(f"Recall: {recall_score(y_test, lr_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test, lr_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, lr_pred))
    
    # Train KNN Model
    print("\n" + "="*50 + "\n")
    print("Training KNN Model...")
    
    # Find optimal k value
    best_k = 3
    best_score = 0
    
    for k in range(1, 21):
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        score = recall_score(y_test, knn.predict(X_test))
        if score > best_score:
            best_score = score
            best_k = k
    
    print(f"Optimal K value: {best_k} with recall: {best_score:.4f}")
    
    # Train KNN with optimal k
    knn_model = KNeighborsClassifier(n_neighbors=best_k)
    knn_model.fit(X_train, y_train)
    knn_pred = knn_model.predict(X_test)
    knn_proba = knn_model.predict_proba(X_test)[:, 1]
    
    # Evaluate KNN
    print("\nKNN Results:")
    print(f"Accuracy: {accuracy_score(y_test, knn_pred):.4f}")
    print(f"Precision: {precision_score(y_test, knn_pred):.4f}")
    print(f"Recall: {recall_score(y_test, knn_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test, knn_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, knn_pred))
    
    # Save models
    joblib.dump(lr_model, 'logistic_regression_model.pkl')
    joblib.dump(knn_model, 'knn_model.pkl')
    
    print("\n" + "="*50)
    print("Models saved successfully!")
    print("- Logistic Regression: logistic_regression_model.pkl")
    print("- KNN Model: knn_model.pkl")
    
    return lr_model, knn_model, X_test, y_test

if __name__ == "__main__":
    train_models()