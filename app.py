import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load models and scaler
@st.cache_resource
def load_models():
    lr_model = joblib.load('logistic_regression_model.pkl')
    knn_model = joblib.load('knn_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return lr_model, knn_model, scaler

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('credit_card_data.csv')
    return df

def main():
    st.title("💳 Credit Card Fraud Detection System")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("📊 Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["🏠 Home", "🔍 Single Transaction Check", "📈 Batch Analysis", "📊 Model Performance", "ℹ️ About"]
    )
    
    # Load models and data
    try:
        lr_model, knn_model, scaler = load_models()
        df = load_data()
    except FileNotFoundError:
        st.error("Models or data not found! Please run data_generate.py and model_train.py first.")
        st.info("Run the following commands:\n"
                "1. python data_generate.py\n"
                "2. python model_train.py\n"
                "3. streamlit run app.py")
        return
    
    # Page routing
    if page == "🏠 Home":
        home_page(df)
    elif page == "🔍 Single Transaction Check":
        single_transaction_page(lr_model, knn_model, scaler)
    elif page == "📈 Batch Analysis":
        batch_analysis_page(lr_model, knn_model, scaler)
    elif page == "📊 Model Performance":
        model_performance_page(df, lr_model, knn_model)
    else:
        about_page()

def home_page(df):
    st.header("🏠 Dashboard Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_transactions = len(df)
    fraud_cases = df['fraud'].sum()
    fraud_rate = (fraud_cases / total_transactions) * 100
    non_fraud = total_transactions - fraud_cases
    
    with col1:
        st.metric("Total Transactions", f"{total_transactions:,}")
    with col2:
        st.metric("Fraudulent Transactions", f"{fraud_cases:,}")
    with col3:
        st.metric("Non-Fraudulent", f"{non_fraud:,}")
    with col4:
        st.metric("Fraud Rate", f"{fraud_rate:.2f}%")
    
    st.markdown("---")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Fraud Distribution")
        fig = px.pie(
            values=[non_fraud, fraud_cases],
            names=['Non-Fraud', 'Fraud'],
            title='Transaction Distribution',
            color_discrete_sequence=['green', 'red']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Feature Importance (Logistic Regression)")
        # Load model for feature importance
        lr_model = joblib.load('logistic_regression_model.pkl')
        feature_names = df.drop('fraud', axis=1).columns
        importance = np.abs(lr_model.coef_[0])
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=True)
        
        fig = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title='Feature Impact on Fraud Detection',
            color='Importance',
            color_continuous_scale='Viridis'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Recent transactions preview
    st.subheader("📋 Recent Transactions Preview")
    st.dataframe(df.head(100), use_container_width=True)

def single_transaction_page(lr_model, knn_model, scaler):
    st.header("🔍 Single Transaction Fraud Check")
    st.markdown("Enter transaction details to check if it's fraudulent")
    
    # Create input fields for features
    col1, col2 = st.columns(2)
    
    with col1:
        transaction_amount = st.number_input("💰 Transaction Amount", min_value=0.0, max_value=100000.0, value=100.0)
        transaction_hour = st.slider("⏰ Transaction Hour", 0, 23, 12)
        customer_age = st.slider("👤 Customer Age", 18, 100, 35)
        location_risk_score = st.slider("📍 Location Risk Score", 0.0, 1.0, 0.3)
        transaction_velocity = st.number_input("⚡ Transaction Velocity (transactions/hour)", min_value=0.0, max_value=100.0, value=1.0)
    
    with col2:
        merchant_category_risk = st.slider("🏪 Merchant Category Risk", 0.0, 1.0, 0.2)
        device_risk_score = st.slider("📱 Device Risk Score", 0.0, 1.0, 0.1)
        previous_fraud_attempts = st.number_input("⚠️ Previous Fraud Attempts", min_value=0, max_value=50, value=0)
        ip_risk_score = st.slider("🌐 IP Risk Score", 0.0, 1.0, 0.2)
        card_usage_frequency = st.number_input("💳 Card Usage Frequency (per day)", min_value=0.0, max_value=50.0, value=2.0)
    
    # Create feature vector
    features = np.array([[
        transaction_amount,
        transaction_hour,
        customer_age,
        location_risk_score,
        transaction_velocity,
        merchant_category_risk,
        device_risk_score,
        previous_fraud_attempts,
        ip_risk_score,
        card_usage_frequency
    ]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Prediction button
    if st.button("🔍 Detect Fraud", type="primary"):
        # Make predictions
        lr_pred = lr_model.predict(features_scaled)[0]
        lr_proba = lr_model.predict_proba(features_scaled)[0]
        
        knn_pred = knn_model.predict(features_scaled)[0]
        knn_proba = knn_model.predict_proba(features_scaled)[0]
        
        # Display results
        st.markdown("---")
        st.subheader("📊 Detection Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Logistic Regression")
            if lr_pred == 1:
                st.error("🚨 **FRAUD DETECTED!**")
                st.warning(f"Fraud Probability: {lr_proba[1]*100:.2f}%")
            else:
                st.success("✅ **Transaction looks legitimate**")
                st.info(f"Fraud Probability: {lr_proba[1]*100:.2f}%")
        
        with col2:
            st.markdown("### K-Nearest Neighbors")
            if knn_pred == 1:
                st.error("🚨 **FRAUD DETECTED!**")
                st.warning(f"Fraud Probability: {knn_proba[1]*100:.2f}%")
            else:
                st.success("✅ **Transaction looks legitimate**")
                st.info(f"Fraud Probability: {knn_proba[1]*100:.2f}%")
        
        # Risk meter
        st.markdown("---")
        st.subheader("🎯 Risk Assessment")
        
        avg_risk = (lr_proba[1] + knn_proba[1]) / 2
        
        # Create gauge chart
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = avg_risk * 100,
            title = {'text': "Overall Fraud Risk Score"},
            domain = {'x': [0, 1], 'y': [0, 1]},
            gauge = {
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkred"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Recommendation
        if avg_risk > 0.7:
            st.error("🔴 **HIGH RISK - BLOCK TRANSACTION** - Immediate investigation required!")
        elif avg_risk > 0.3:
            st.warning("🟡 **MEDIUM RISK - Additional verification required**")
        else:
            st.success("🟢 **LOW RISK - Transaction approved**")

def batch_analysis_page(lr_model, knn_model, scaler):
    st.header("📈 Batch Transaction Analysis")
    st.markdown("Upload a CSV file with multiple transactions for batch fraud detection")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        # Read uploaded file
        batch_df = pd.read_csv(uploaded_file)
        
        st.subheader("📋 Uploaded Transactions")
        st.dataframe(batch_df.head(), use_container_width=True)
        
        # Check if required columns exist
        required_columns = [
            'transaction_amount', 'transaction_hour', 'customer_age',
            'location_risk_score', 'transaction_velocity', 'merchant_category_risk',
            'device_risk_score', 'previous_fraud_attempts', 'ip_risk_score',
            'card_usage_frequency'
        ]
        
        if all(col in batch_df.columns for col in required_columns):
            if st.button("🔍 Analyze Batch"):
                with st.spinner("Analyzing transactions..."):
                    # Scale features
                    features_scaled = scaler.transform(batch_df[required_columns])
                    
                    # Make predictions
                    lr_predictions = lr_model.predict(features_scaled)
                    lr_probabilities = lr_model.predict_proba(features_scaled)[:, 1]
                    
                    knn_predictions = knn_model.predict(features_scaled)
                    knn_probabilities = knn_model.predict_proba(features_scaled)[:, 1]
                    
                    # Add results to dataframe
                    batch_df['LR_Prediction'] = lr_predictions
                    batch_df['LR_Fraud_Probability'] = lr_probabilities
                    batch_df['KNN_Prediction'] = knn_predictions
                    batch_df['KNN_Fraud_Probability'] = knn_probabilities
                    batch_df['Final_Risk'] = (lr_probabilities + knn_probabilities) / 2
                    
                    # Display results
                    st.subheader("📊 Analysis Results")
                    
                    # Summary metrics
                    col1, col2, col3 = st.columns(3)
                    
                    fraud_by_lr = (lr_predictions == 1).sum()
                    fraud_by_knn = (knn_predictions == 1).sum()
                    high_risk = (batch_df['Final_Risk'] > 0.7).sum()
                    
                    with col1:
                        st.metric("Fraud detected by LR", fraud_by_lr)
                    with col2:
                        st.metric("Fraud detected by KNN", fraud_by_knn)
                    with col3:
                        st.metric("High Risk Transactions", high_risk)
                    
                    # Show results table
                    st.subheader("Detailed Results")
                    st.dataframe(
                        batch_df[[
                            'transaction_amount', 'LR_Prediction', 'LR_Fraud_Probability',
                            'KNN_Prediction', 'KNN_Fraud_Probability', 'Final_Risk'
                        ]].head(100),
                        use_container_width=True
                    )
                    
                    # Download results
                    csv = batch_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="fraud_detection_results.csv",
                        mime="text/csv"
                    )
                    
                    # Visualization
                    st.subheader("Risk Distribution")
                    fig = px.histogram(
                        batch_df,
                        x='Final_Risk',
                        nbins=50,
                        title='Risk Score Distribution',
                        color_discrete_sequence=['red']
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.error(f"CSV must contain columns: {required_columns}")

def model_performance_page(df, lr_model, knn_model):
    st.header("📊 Model Performance Analysis")
    
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
    
    # Prepare data
    X = df.drop('fraud', axis=1)
    y = df['fraud']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Get predictions
    lr_pred = lr_model.predict(X_test)
    lr_proba = lr_model.predict_proba(X_test)[:, 1]
    
    knn_pred = knn_model.predict(X_test)
    knn_proba = knn_model.predict_proba(X_test)[:, 1]
    
    # ROC Curves
    st.subheader("ROC Curves Comparison")
    
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_proba)
    fpr_knn, tpr_knn, _ = roc_curve(y_test, knn_proba)
    
    roc_auc_lr = auc(fpr_lr, tpr_lr)
    roc_auc_knn = auc(fpr_knn, tpr_knn)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr_lr, y=tpr_lr, mode='lines', name=f'Logistic Regression (AUC = {roc_auc_lr:.3f})'))
    fig.add_trace(go.Scatter(x=fpr_knn, y=tpr_knn, mode='lines', name=f'KNN (AUC = {roc_auc_knn:.3f})'))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random Classifier', line=dict(dash='dash')))
    
    fig.update_layout(
        title='ROC Curves',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        width=800,
        height=600
    )
    
    st.plotly_chart(fig)
    
    # Metrics comparison
    st.subheader("Performance Metrics")
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    metrics_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        'Logistic Regression': [
            accuracy_score(y_test, lr_pred),
            precision_score(y_test, lr_pred),
            recall_score(y_test, lr_pred),
            f1_score(y_test, lr_pred)
        ],
        'KNN': [
            accuracy_score(y_test, knn_pred),
            precision_score(y_test, knn_pred),
            recall_score(y_test, knn_pred),
            f1_score(y_test, knn_pred)
        ]
    }
    
    metrics_df = pd.DataFrame(metrics_data)
    st.dataframe(metrics_df.style.format({'Logistic Regression': '{:.4f}', 'KNN': '{:.4f}'}), use_container_width=True)
    
    # Confusion Matrices
    st.subheader("Confusion Matrices")
    
    col1, col2 = st.columns(2)
    
    # Logistic Regression Confusion Matrix
    lr_cm = confusion_matrix(y_test, lr_pred)
    fig_lr = px.imshow(
        lr_cm,
        text_auto=True,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=['Non-Fraud', 'Fraud'],
        y=['Non-Fraud', 'Fraud'],
        title="Logistic Regression",
        color_continuous_scale='Blues'
    )
    col1.plotly_chart(fig_lr, use_container_width=True)
    
    # KNN Confusion Matrix
    knn_cm = confusion_matrix(y_test, knn_pred)
    fig_knn = px.imshow(
        knn_cm,
        text_auto=True,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=['Non-Fraud', 'Fraud'],
        y=['Non-Fraud', 'Fraud'],
        title="KNN",
        color_continuous_scale='Greens'
    )
    col2.plotly_chart(fig_knn, use_container_width=True)

def about_page():
    st.header("ℹ️ About This Project")
    
    st.markdown("""
    ### Credit Card Fraud Detection System
    
    This application uses Machine Learning to detect fraudulent credit card transactions in real-time.
    
    **Features:**
    - 🔍 Real-time fraud detection for single transactions
    - 📊 Batch processing for multiple transactions
    - 📈 Model performance comparison
    - 🎯 Risk assessment and scoring
    
    **Models Used:**
    1. **Logistic Regression**: 
       - Fast and interpretable
       - Good for binary classification
       - Provides probability scores
    
    2. **K-Nearest Neighbors (KNN)**:
       - Non-parametric algorithm
       - Effective for pattern recognition
       - Good for imbalanced datasets
    
    **Key Metrics:**
    - **Precision**: How many flagged transactions are actually fraudulent
    - **Recall**: How many actual frauds were detected
    - **F1-Score**: Harmonic mean of precision and recall
    - **ROC-AUC**: Model's ability to distinguish between classes
    
    **Technologies Used:**
    - Python
    - Scikit-learn for ML models
    - Streamlit for web interface
    - Plotly for interactive visualizations
    - Pandas for data manipulation
    
    **Dataset Information:**
    - Synthetic credit card transaction data
    - 10 features including transaction amount, location risk, device risk, etc.
    - Imbalanced dataset (fraud ~0.3% of transactions)
    
    **How to Use:**
    1. Navigate to "Single Transaction Check" for real-time fraud detection
    2. Upload a CSV file in "Batch Analysis" for multiple transactions
    3. Check model performance in "Model Performance" section
    
    **Note:** This is a demonstration system using synthetic data. For production use, you would need real transaction data and additional security measures.
    """)

if __name__ == "__main__":
    main()