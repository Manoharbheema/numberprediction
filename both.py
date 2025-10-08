import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2


(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, -1)  # Shape -> (28, 28, 1)
x_test = np.expand_dims(x_test, -1)

num_classes = 10
y_train = tf.keras.utils.to_categorical(y_train, num_classes)
y_test = tf.keras.utils.to_categorical(y_test, num_classes)


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])


history = model.fit(
    x_train, y_train,
    validation_split=0.1,
    epochs=5,
    batch_size=64,
    verbose=2
)


test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n Test Accuracy: {test_acc:.4f}")


model.save("handwritten_cnn.keras")
print(" Model saved as 'handwritten_cnn.keras'")


loaded_model = tf.keras.models.load_model("handwritten_cnn.keras")

# Take one test image
img = x_test[0]

# Display the image (optional)
plt.imshow(img.squeeze(), cmap="gray")
plt.title("Test Image")
plt.show()

# Prepare image for prediction
img_input = np.expand_dims(img, axis=0)  # shape: (1, 28, 28, 1)

# Predict the digit
prediction = loaded_model.predict(img_input)
predicted_label = np.argmax(prediction)

print(f" Predicted Label: {predicted_label}")
