from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM,Dense,Dropout
from config import SEQUENCE_LENGTH

def build_model():

    model = Sequential()

    model.add(LSTM(
        64,
        input_shape=(SEQUENCE_LENGTH,5),
        return_sequences=True
    ))

    model.add(Dropout(0.3))

    model.add(LSTM(32))

    model.add(Dense(16,activation="relu"))

    model.add(Dense(1,activation="sigmoid"))

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model