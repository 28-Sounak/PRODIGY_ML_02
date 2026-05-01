import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    """
    Load dataset from CSV file
    """
    df = pd.read_csv(path)
    return df

def preprocess_data(df):
    """
    Clean and preprocess the dataset
    """
    # Rename columns for easier handling
    df = df.rename(columns={
        'Annual Income (k$)': 'AnnualIncome',
        'Spending Score (1-100)': 'SpendingScore'
    })

    # Select features for clustering
    X = df[['AnnualIncome', 'SpendingScore']]

    # Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler, df