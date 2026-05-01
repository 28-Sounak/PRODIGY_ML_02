from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np
import os

app = Flask(__name__)

# Base directory (fixes path issues)
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# Load dataset
data_path = os.path.join(BASE_DIR, "outputs", "reports", "clustered_customers.csv")
df = pd.read_csv(data_path)

# Load model
model_path = os.path.join(BASE_DIR, "models", "model.pkl")
with open(model_path, "rb") as f:
    model = pickle.load(f)

# Cluster labels (for better output)
cluster_labels = {
    0: "Low Income, Low Spending",
    1: "High Income, Low Spending",
    2: "High Income, High Spending 💰",
    3: "Low Income, High Spending 🎯",
    4: "Average Customers"
}

# Add readable segment column
df["Segment"] = df["Cluster"].map(cluster_labels)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction_text = None

    if request.method == "POST":
        try:
            income = float(request.form["income"])
            score = float(request.form["score"])

            new_data = np.array([[income, score]])
            cluster = model.predict(new_data)[0]

            prediction_text = f"Cluster {cluster}: {cluster_labels.get(cluster)}"

        except Exception as e:
            prediction_text = f"Error: {str(e)}"

    return render_template(
        "index.html",
        table=df.head(20).to_html(classes="table table-bordered table-striped", index=False),
        prediction_text=prediction_text
    )

if __name__ == "__main__":
    app.run(debug=True)