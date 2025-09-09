import tensorflow as tf
import numpy as np

# Dummy dataset: features = [hours_sleep, cups_coffee, screen_time_minutes]
# target = sleep quality score (0 to 100)
np.random.seed(42)
X = np.random.randint(low=[4,0,30], high=[10,5,180], size=(200,3))
y = (X[:,0]*10 - X[:,1]*5 - X[:,2]*0.2 + np.random.randn(200)*5).reshape(-1,1)  # simulated relation

# Define model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(32, activation="relu", input_shape=(3,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1)
])

# Compile model
model.compile(optimizer="adam", loss="mse")

# Train the model
model.fit(X, y, epochs=1500, verbose=1)

# Save the trained model to the same file used in deployment
model.save("model.h5")
print("Sleep quality model saved as model.h5")
