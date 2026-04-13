import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

def test_models():
    """
    Test the trained models on test data
    """
    # Load models
    lr_model = joblib.load('logistic_regression_model.pkl')
    knn_model = joblib.load('knn_model.pkl')
    
    # Load data
    df = pd.read_csv('credit_card_data.csv')
    X = df.drop('fraud', axis=1)
    y = df['fraud']
    
    # Use same test split as training
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Make predictions
    lr_pred = lr_model.predict(X_test)
    lr_proba = lr_model.predict_proba(X_test)[:, 1]
    
    knn_pred = knn_model.predict(X_test)
    knn_proba = knn_model.predict_proba(X_test)[:, 1]
    
    # Compare results
    results = {
        'Model': ['Logistic Regression', 'KNN'],
        'Accuracy': [
            accuracy_score(y_test, lr_pred),
            accuracy_score(y_test, knn_pred)
        ],
        'Precision': [
            precision_score(y_test, lr_pred),
            precision_score(y_test, knn_pred)
        ],
        'Recall': [
            recall_score(y_test, lr_pred),
            recall_score(y_test, knn_pred)
        ],
        'F1-Score': [
            f1_score(y_test, lr_pred),
            f1_score(y_test, knn_pred)
        ],
        'ROC-AUC': [
            roc_auc_score(y_test, lr_proba),
            roc_auc_score(y_test, knn_proba)
        ]
    }
    
    results_df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("MODEL COMPARISON RESULTS")
    print("="*60)
    print(results_df.to_string(index=False))
    
    # Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Logistic Regression Confusion Matrix
    lr_cm = confusion_matrix(y_test, lr_pred)
    sns.heatmap(lr_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('Logistic Regression - Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    # KNN Confusion Matrix
    knn_cm = confusion_matrix(y_test, knn_pred)
    sns.heatmap(knn_cm, annot=True, fmt='d', cmap='Greens', ax=axes[1])
    axes[1].set_title('KNN - Confusion Matrix')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png')
    plt.show()
    
    # Additional analysis
    print("\n" + "="*60)
    print("DETAILED ANALYSIS")
    print("="*60)
    
    # False positives and false negatives
    lr_fp = lr_cm[0, 1]
    lr_fn = lr_cm[1, 0]
    knn_fp = knn_cm[0, 1]
    knn_fn = knn_cm[1, 0]
    
    print(f"\nLogistic Regression:")
    print(f"  False Positives (False Alarms): {lr_fp}")
    print(f"  False Negatives (Missed Fraud): {lr_fn}")
    
    print(f"\nKNN:")
    print(f"  False Positives (False Alarms): {knn_fp}")
    print(f"  False Negatives (Missed Fraud): {knn_fn}")
    
    # Recommendation
    print("\n" + "="*60)
    print("RECOMMENDATION")
    print("="*60)
    
    if recall_score(y_test, lr_pred) > recall_score(y_test, knn_pred):
        print("✅ Logistic Regression performs better at catching fraud (higher recall)")
        print("   Recommended for fraud detection to minimize missed fraud cases")
    else:
        print("✅ KNN performs better at catching fraud (higher recall)")
        print("   Recommended for fraud detection to minimize missed fraud cases")
    
    return results_df

if __name__ == "__main__":
    test_models()