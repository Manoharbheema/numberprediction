import tensorflow as tf
import numpy as np
import cv2

# Load trained model
model = tf.keras.models.load_model("handwritten_cnn.keras")

# Example: take a single test image from MNIST
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
img = x_test[0]

# Preprocess same as training
img_input = img.astype("float32") / 255.0
img_input = np.expand_dims(img_input, axis=-1)
img_input = np.expand_dims(img_input, axis=0)

# Predict
prediction = model.predict(img_input)
predicted_label = np.argmax(prediction)

print(f"Predicted Label: {predicted_label}")

