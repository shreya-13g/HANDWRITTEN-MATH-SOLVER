# ==========================================================
# Handwritten Digit Recognizer - Model Training Script
# Author: Shreya Gupta
# ==========================================================

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

from sklearn.metrics import confusion_matrix, classification_report


# ==========================================================
# STEP 1 : Load Dataset
# ==========================================================

print("Loading MNIST Dataset...\n")

(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

print("Training Images Shape :", train_images.shape)
print("Training Labels Shape :", train_labels.shape)

print("Testing Images Shape :", test_images.shape)
print("Testing Labels Shape :", test_labels.shape)


# ==========================================================
# STEP 2 : Data Preprocessing
# ==========================================================

# Normalize images
train_images = train_images.astype("float32") / 255.0
test_images = test_images.astype("float32") / 255.0

# Reshape for CNN
train_images = train_images.reshape(-1, 28, 28, 1)
test_images = test_images.reshape(-1, 28, 28, 1)

# One-Hot Encoding
train_labels = to_categorical(train_labels, 10)
test_labels = to_categorical(test_labels, 10)

print("\nData Preprocessing Completed.\n")


# ==========================================================
# STEP 3 : Build CNN Model
# ==========================================================

print("Building CNN Model...\n")

model = Sequential()

# First Convolution Layer
model.add(
    Conv2D(
        filters=32,
        kernel_size=(3,3),
        activation="relu",
        input_shape=(28,28,1)
    )
)

# First Pooling Layer
model.add(
    MaxPooling2D(pool_size=(2,2))
)

# Second Convolution Layer
model.add(
    Conv2D(
        filters=64,
        kernel_size=(3,3),
        activation="relu"
    )
)

# Second Pooling Layer
model.add(
    MaxPooling2D(pool_size=(2,2))
)

# Flatten Layer
model.add(Flatten())

# Fully Connected Layer
model.add(Dense(128, activation="relu"))

# Dropout Layer
model.add(Dropout(0.5))

# Output Layer
model.add(Dense(10, activation="softmax"))

print("CNN Model Created Successfully.\n")

model.summary()


# ==========================================================
# STEP 4 : Compile Model
# ==========================================================

model.compile(

    optimizer="adam",

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)

print("\nModel Compiled Successfully.\n")


# ==========================================================
# STEP 5 : Train Model
# ==========================================================

print("Training Started...\n")

history = model.fit(

    train_images,

    train_labels,

    epochs=15,

    batch_size=32,

    validation_data=(test_images, test_labels)

)


# ==========================================================
# STEP 6 : Evaluate Model
# ==========================================================

print("\nEvaluating Model...\n")

loss, accuracy = model.evaluate(

    test_images,

    test_labels,

    verbose=0

)

print(f"Test Accuracy : {accuracy*100:.2f}%")

print(f"Test Loss : {loss:.4f}")


# ==========================================================
# STEP 7 : Save Model
# ==========================================================

model.save("digit_classifier.keras")

print("\nModel Saved Successfully!")
print("File Name : digit_classifier.keras")


# ==========================================================
# STEP 8 : Confusion Matrix
# ==========================================================

print("\nGenerating Confusion Matrix...\n")

predictions = model.predict(test_images)

predicted_labels = np.argmax(predictions, axis=1)

true_labels = np.argmax(test_labels, axis=1)

cm = confusion_matrix(

    true_labels,

    predicted_labels

)

print(cm)


# ==========================================================
# STEP 9 : Classification Report
# ==========================================================

print("\nClassification Report\n")

print(

    classification_report(

        true_labels,

        predicted_labels

    )

)


# ==========================================================
# STEP 10 : Plot Confusion Matrix
# ==========================================================

plt.figure(figsize=(8,8))

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.xlabel("Predicted Label")

plt.ylabel("True Label")

plt.xticks(range(10))

plt.yticks(range(10))

plt.colorbar()

plt.show()


# ==========================================================
# STEP 11 : Plot Accuracy Graph
# ==========================================================

plt.figure(figsize=(8,5))

plt.plot(history.history["accuracy"], label="Training Accuracy")

plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Model Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.show()


# ==========================================================
# STEP 12 : Plot Loss Graph
# ==========================================================

plt.figure(figsize=(8,5))

plt.plot(history.history["loss"], label="Training Loss")

plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Model Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.show()


print("\n======================================")
print("Model Training Completed Successfully!")
print("======================================")