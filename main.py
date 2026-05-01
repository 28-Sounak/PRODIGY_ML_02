from src.data_preprocessing import load_data, preprocess_data
from src.train_module import train_kmeans
from src.utils import save_model, save_plot
import os

def main():
    # Step 1: Load dataset
    df = load_data("data/Mall_Customers.csv")

    # Step 2: Preprocess data
    X_scaled, scaler, df = preprocess_data(df)

    # Step 3: Train K-Means model
    model, labels = train_kmeans(X_scaled, k=5)

    # Step 4: Add cluster labels to dataframe
    df['Cluster'] = labels

    # Step 5: Save results
    os.makedirs("outputs/reports", exist_ok=True)
    df.to_csv("outputs/reports/clustered_customers.csv", index=False)

    # Step 6: Save plot
    save_plot(df, labels)

    # Step 7: Save model
    save_model(model)

    print("✅ Clustering complete!")
    print("📁 Check outputs folder for results")

if __name__ == "__main__":
    main()