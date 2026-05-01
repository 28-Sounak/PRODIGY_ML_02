import numpy as np
from src.utils import load_model

def predict_cluster(new_data):
    """
    new_data = [[income, score]]
    """
    model = load_model()
    prediction = model.predict(np.array(new_data))
    return prediction