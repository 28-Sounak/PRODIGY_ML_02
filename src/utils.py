import os
import pickle
import matplotlib.pyplot as plt

def save_model(model, path = 'models/model.pkl'):
    with open(path, 'wb') as f:
        pickle.dump(model, f)

def load_model(path = 'models/model.pkl'):
    with open(path, 'rb') as f:
        model = pickle.load(f)
    return model

def save_plot(df, labels):
    plt.figure()
    plt.scatter(df['AnnualIncome'], df['SpendingScore'], c=labels)
    plt.xlabel("Annual Income")
    plt.ylabel("Spending Score")
    plt.title("Customer Segmentation")
    
    plt.savefig("outputs/plots/cluster_plot.png")
    plt.close()