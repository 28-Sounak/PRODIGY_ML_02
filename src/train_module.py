from sklearn.cluster import KMeans

def train_kmeans(x, k = 5):
    model = KMeans(n_clusters=k, random_state=42)
    labels = model.fit_predict(x)
    return model, labels