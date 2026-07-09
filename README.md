# 🤖 Handwritten Digit Recognizer

A Machine Learning web application that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN). Users can draw a digit on a canvas, and the application predicts the digit along with its confidence score in real time.

---

## 📌 Features

- ✍️ Draw handwritten digits directly on the canvas
- 🧠 CNN-based digit recognition using TensorFlow/Keras
- 📊 Displays prediction confidence score
- 🌐 Interactive Flask web application
- 🎨 Clean and responsive user interface
- 💾 Trained on the MNIST handwritten digit dataset
- 📈 Includes Confusion Matrix and Classification Report for evaluation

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
- NumPy
- OpenCV
- Scikit-learn
- Matplotlib

---

## 📂 Project Structure

```
HANDWRITTEN-MATH-SOLVER/
│
├── app.py
├── train_model.py
├── digit_classifier.keras
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── train-images.idx3-ubyte
│   ├── train-labels.idx1-ubyte
│   ├── t10k-images.idx3-ubyte
│   └── t10k-labels.idx1-ubyte
│
├── notebooks/
│   └── data_loading.ipynb
│
├── templates/
│   └── index.html
│
└── .gitignore
```

---

## 🚀 Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/shreya-13g/HANDWRITTEN-MATH-SOLVER.git
```

### 2️⃣ Navigate to the project folder

```bash
cd HANDWRITTEN-MATH-SOLVER
```

### 3️⃣ Install the required libraries

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

Run the following command:

```bash
python train_model.py
```

This will:

- Download the MNIST dataset (if needed)
- Train the CNN model
- Evaluate model performance
- Generate the Confusion Matrix
- Display Accuracy and Loss graphs
- Save the trained model as `digit_classifier.keras`

---

## ▶️ Run the Web Application

Start the Flask server:

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

Draw a digit on the canvas and click **Predict** to see the predicted digit and its confidence score.

---

## 🧠 CNN Model Architecture

```
Input Image (28 × 28 × 1)
        │
        ▼
Conv2D (32 Filters, ReLU)
        │
        ▼
MaxPooling2D
        │
        ▼
Conv2D (64 Filters, ReLU)
        │
        ▼
MaxPooling2D
        │
        ▼
Flatten
        │
        ▼
Dense (128 Neurons, ReLU)
        │
        ▼
Dropout (0.5)
        │
        ▼
Dense (10 Neurons, Softmax)
```

---

## 📊 Model Evaluation

The model is evaluated using:

- Test Accuracy
- Confusion Matrix
- Classification Report
- Accuracy Graph
- Loss Graph

The trained CNN achieves high accuracy on the MNIST handwritten digit dataset and provides real-time predictions through a Flask web interface.

---

## 🔮 Future Improvements

- Improve preprocessing for better digit recognition
- Add image upload functionality
- Support handwritten mathematical expressions
- Dark mode interface
- Mobile responsive design
- Deploy the application using Render or Railway
- Add user authentication and prediction history

---

## 👩‍💻 Author

**Shreya Gupta**

B.Tech Computer Science (AI & ML)

UPES, Dehradun

GitHub: https://github.com/shreya-13g

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.

It motivates me to build more exciting AI and Machine Learning projects.