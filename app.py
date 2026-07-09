from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io
import base64
import cv2

# Create Flask app
app = Flask(__name__)

# Load the trained CNN model
model = load_model("digit_classifier.keras")
# If your model is inside the models folder:
# model = load_model("models/digit_classifier.keras")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON data sent from JavaScript
        data = request.get_json()

        # Get Base64 image
        image_data = data["image"]

        # Remove Base64 header
        image_data = image_data.split(",")[1]

        # Decode Base64 image
        image_bytes = base64.b64decode(image_data)

        # Open image using Pillow
        img = Image.open(io.BytesIO(image_bytes)).convert("L")

        # Convert image to NumPy array
        img = np.array(img)

        # Invert colors (MNIST uses white digit on black background)
        img = 255 - img

        # Convert image to binary
        _, thresh = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY)

        # Find contours
        contours, _ = cv2.findContours(
            thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # Crop the largest contour
        if contours:
            contour = max(contours, key=cv2.contourArea)

            x, y, w, h = cv2.boundingRect(contour)

            digit = thresh[y:y+h, x:x+w]

            # Add padding
            digit = cv2.copyMakeBorder(
                digit,
                20,
                20,
                20,
                20,
                cv2.BORDER_CONSTANT,
                value=0
            )
        else:
            digit = thresh

        # Resize to 28x28
        digit = cv2.resize(digit, (28, 28))

        # Normalize pixel values
        digit = digit.astype("float32") / 255.0

        # Reshape for CNN
        digit = digit.reshape(1, 28, 28, 1)

        # Predict using CNN
        prediction = model.predict(digit, verbose=0)

        # Get predicted digit
        predicted_digit = int(np.argmax(prediction))

        # Get confidence
        confidence = float(np.max(prediction) * 100)

        # Send prediction back to frontend
        return jsonify({
            "prediction": predicted_digit,
            "confidence": round(confidence, 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })


if __name__ == "__main__":
    app.run(debug=True)