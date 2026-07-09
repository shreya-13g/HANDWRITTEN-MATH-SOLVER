# 🤖 Handwritten Digit Recognizer

A Machine Learning web application that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN). Users can draw a digit on a canvas, and the application predicts the digit along with its confidence score in real time.

---

## 📌 Features

- ✍️ Draw handwritten digits on a canvas
- 🧠 CNN-based digit recognition
- 📊 Displays prediction confidence
- 🌐 Flask web application
- 🎨 Interactive and user-friendly interface
- 💾 Trained on the MNIST dataset
- 📈 Includes Confusion Matrix and Classification Report

---

## 🛠️ Tech Stack

### Frontend
- HTML5
- CSS3
- JavaScript

### Backend
- Flask
- Python

### Machine Learning
- TensorFlow
- Keras
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib

---

## 📂 Project Structure

```
handwritten-digit-recognizer/
│
├── app.py
├── train_model.py
├── digit_classifier.keras
├── requirements.txt
├── README.md
│
├── templates/
│   └── index.html
│
├── screenshots/
│   ├── home.png
│   ├── prediction.png
│   ├── confusion_matrix.png
│   ├── accuracy_graph.png
│   └── loss_graph.png
│
└── notebook.ipynb (Optional)
```

---

## 🚀 Installation

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/handwritten-digit-recognizer.git
```

Move into the project folder

```bash
cd handwritten-digit-recognizer
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

Run:

```bash
python train_model.py
```

This will:

- Download the MNIST dataset
- Train the CNN model
- Evaluate the model
- Generate the Confusion Matrix
- Generate the Accuracy and Loss graphs
- Save the trained model as `digit_classifier.keras`

---

## ▶️ Run the Application

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## 📊 Model Architecture

```
Input Image (28×28×1)

↓

Conv2D (32 Filters)

↓

MaxPooling2D

↓

Conv2D (64 Filters)

↓

MaxPooling2D

↓

Flatten

↓

Dense (128)

↓

Dropout (0.5)

↓

Output Layer (10 Classes)
```

---

## 📈 Model Evaluation

The model is evaluated using:

- Test Accuracy
- Confusion Matrix
- Classification Report
- Accuracy Graph
- Loss Graph

---

## 📷 Screenshots

### Home Page

(Add screenshot here)

---

### Prediction Result

(Add screenshot here)

---

### Confusion Matrix

(Add screenshot here)

---

### Accuracy Graph

(Add screenshot here)

---

### Loss Graph

(Add screenshot here)

---

## 🔮 Future Improvements

- Upload handwritten images for prediction
- Better preprocessing for browser-drawn digits
- Dark mode interface
- Mobile responsive UI
- Support for handwritten mathematical expressions
- Deploy the application online

---

## 👩‍💻 Author

**Shreya Gupta**

B.Tech CSE (AI & ML)

UPES Dehradun

---

## ⭐ If you like this project

Please consider giving it a ⭐ on GitHub.