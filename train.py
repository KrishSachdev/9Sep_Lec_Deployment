import tensorflow as tf
import numpy as np

# Generate some dummy data (replace with your real dataset)
X = np.array([[i] for i in range(100)], dtype=float)
y = np.array([[2*i + 1] for i in range(100)], dtype=float)  # simple linear relation y=2x+1

# Define a simple Sequential model with 1 hidden layer
model = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation="relu", input_shape=(1,)),
    tf.keras.layers.Dense(1)
])

# Compile model
model.compile(optimizer="adam", loss="mse")

# Train model — increase epochs to 500
model.fit(X, y, epochs=500, verbose=1)

# Save the model
model.save("model.h5")
print("Model saved as model.h5")
