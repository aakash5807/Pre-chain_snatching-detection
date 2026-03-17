import os
import numpy as np
from model import build_model
from config import MODEL_PATH, EPOCHS, BATCH_SIZE
from tensorflow.keras.callbacks import ModelCheckpoint

# Ensure models folder exists
os.makedirs("models", exist_ok=True)

# Load dataset
X_train = np.load("data/processed/X_train.npy")
y_train = np.load("data/processed/y_train.npy")

print("Dataset loaded")
print("X shape:", X_train.shape)
print("y shape:", y_train.shape)

# Build model
model = build_model()

# Save best model during training
checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    callbacks=[checkpoint]
)

# Save final model
model.save(MODEL_PATH)

print("Training complete")
print("Model saved at:", MODEL_PATH)