import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

SEQ_LEN = 30

df = pd.read_csv("data/trajectories/features.csv")

features = df[["x","y","speed","acceleration","direction"]].values.astype("float32")
labels = df["label"].values.astype("int32")

X=[]
y=[]

for i in range(len(features)-SEQ_LEN):
    X.append(features[i:i+SEQ_LEN])
    y.append(labels[i+SEQ_LEN])

X=np.array(X,dtype="float32")
y=np.array(y,dtype="int32")

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2
)

np.save("data/processed/X_train.npy",X_train)
np.save("data/processed/X_test.npy",X_test)
np.save("data/processed/y_train.npy",y_train)
np.save("data/processed/y_test.npy",y_test)

print("Dataset ready")