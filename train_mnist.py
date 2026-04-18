"""Train and save MNIST model → models/mnist_model.h5"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import os

os.makedirs("models", exist_ok=True)

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train[..., np.newaxis] / 255.0
x_test  = x_test[...,  np.newaxis] / 255.0

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train,
          epochs=10,
          validation_data=(x_test, y_test),
          callbacks=[tf.keras.callbacks.ModelCheckpoint(
              "models/mnist_model.h5", save_best_only=True, monitor="val_accuracy")])

_, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n✅ MNIST model saved | Test acc: {acc:.4f}")
