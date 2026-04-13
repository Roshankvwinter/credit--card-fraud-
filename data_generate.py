import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
import joblib

def generate_credit_card_data():
    """
    Generate synthetic credit card transaction data
    """
    # Generate synthetic data with imbalance (fraud is rare)
    X, y = make_classification(
        n_samples=10000,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_clusters_per_class=1,
        weights=[0.997, 0.003],  # 0.3% fraud rate
        flip_y=0.01,
        random_state=42
    )
    
    # Create feature names
    feature_names = [
        'transaction_amount',
        'transaction_hour',
        'customer_age',
        'location_risk_score',
        'transaction_velocity',
        'merchant_category_risk',
        'device_risk_score',
        'previous_fraud_attempts',
        'ip_risk_score',
        'card_usage_frequency'
    ]
    
    # Create DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    df['fraud'] = y
    
    # Scale numerical features
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[feature_names])
    df[feature_names] = scaled_features
    
    # Save the scaler for later use
    joblib.dump(scaler, 'scaler.pkl')
    
    # Save the data
    df.to_csv('credit_card_data.csv', index=False)
    
    print(f"Dataset created successfully!")
    print(f"Total transactions: {len(df)}")
    print(f"Fraudulent transactions: {df['fraud'].sum()}")
    print(f"Non-fraudulent transactions: {len(df) - df['fraud'].sum()}")
    print(f"Fraud percentage: {df['fraud'].mean() * 100:.2f}%")
    
    return df

if __name__ == "__main__":
    generate_credit_card_data()