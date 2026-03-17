import cv2
import numpy as np
from tensorflow.keras.models import load_model
from config import MODEL_PATH

model = load_model(MODEL_PATH)

def predict(sequence):

    sequence = np.expand_dims(sequence,axis=0)

    pred = model.predict(sequence)

    if pred>0.5:
        return "HIGH RISK"
    else:
        return "NORMAL"