# 🧠 CIFAR-10 Image Classification using CNN (PyTorch)

## 📌 Project Overview

This project implements a **Convolutional Neural Network (CNN)** from scratch using PyTorch to classify images from the CIFAR-10 dataset.

The model learns to recognize patterns in images such as edges, textures, and shapes, and classifies them into one of 10 categories.

---

## 🎯 Objectives

* Understand how CNNs work in practice
* Build a deep learning pipeline from scratch
* Train and evaluate a model on real-world image data
* Structure code in a modular, production-style format

---

## 🗂️ Dataset

This project uses the **CIFAR-10 dataset**, which contains:

* 60,000 color images (32x32 pixels)
* 10 classes:

  * Airplane
  * Automobile
  * Bird
  * Cat
  * Deer
  * Dog
  * Frog
  * Horse
  * Ship
  * Truck

Split:

* 50,000 training images
* 10,000 test images

---

## 🧠 Model Architecture

The CNN consists of two main parts:

### 🔍 1. Feature Extraction (Convolution Layers)

* Conv2D → ReLU → MaxPooling
* Increasing channels: 3 → 32 → 64 → 128
* Extracts spatial features from images

### 🔢 2. Classification (Fully Connected Layers)

* Flatten layer
* Linear → ReLU → Linear
* Outputs probabilities for 10 classes

---

## ⚙️ Tech Stack

* Python
* PyTorch
* Torchvision
* NumPy
* Matplotlib (optional for visualization)

---

## 📁 Project Structure

```
cifar10-cnn/
│
├── data/                  # Dataset (auto-downloaded)
├── models/
│   └── cnn.py            # CNN architecture
│
├── utils/
│   ├── train.py          # Training logic
│   ├── evaluate.py       # Evaluation logic
│
├── main.py               # Entry point
├── requirements.txt      # Dependencies
├── README.md             # Documentation
├── .gitignore
```

---

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/cifar10-cnn.git
cd cifar10-cnn
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

```bash
python main.py
```

---

## 📊 Training Process

* Images are normalized to range [-1, 1]
* Model is trained using:

  * Loss Function: CrossEntropyLoss
  * Optimizer: Adam
* Training is performed for multiple epochs

---

## 📈 Results

| Metric     | Value   |
| ---------- | ------- |
| Accuracy   | ~60–70% |
| Epochs     | 10      |
| Batch Size | 64      |

> Note: Accuracy can be improved with model tuning.

---

## 🔍 Key Learnings

* Understanding how CNN extracts features from images
* Importance of normalization and batching
* Backpropagation and weight updates
* Model evaluation and accuracy calculation

---

## 🚀 Future Improvements

* Add Batch Normalization
* Add Dropout to prevent overfitting
* Use Data Augmentation
* Train on GPU for faster performance
* Improve accuracy to 80%+
* Save and load trained models
* Visualize feature maps

---


## 💡 How CNN Works (Simple Explanation)

1. Image → Converted into numerical tensor
2. Convolution → Detects patterns (edges, shapes)
3. Pooling → Reduces size and keeps important features
4. Fully Connected Layers → Classifies image

---


## 📜 License

This project is open-source and available under the MIT License.

---



# cifar10-image-classification-cnn
