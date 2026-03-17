import numpy as np
from config import SEQUENCE_LENGTH

def create_sequences(features,labels):

    X=[]
    y=[]

    for i in range(len(features)-SEQUENCE_LENGTH):

        X.append(features[i:i+SEQUENCE_LENGTH])
        y.append(labels[i+SEQUENCE_LENGTH])

    return np.array(X),np.array(y)