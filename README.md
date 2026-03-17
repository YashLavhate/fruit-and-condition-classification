# 🍎 Fruit Classification & Condition Detection

## 🔹 Project Overview
This project is a deep learning–based web application that classifies fruit images and detects their condition (Natural, Rotten, Artificial).  
It combines pre-trained models and custom-trained models to ensure accurate and reliable predictions.

---

## 🚀 Features
- Fruit type classification (Apple, Banana, etc.)
- Condition detection (Natural, Rotten, Artificial)
- Pre-detection using MobileNetV2 to verify fruit images
- Confidence threshold-based prediction validation
- Interactive UI using Streamlit
- Displays prediction probabilities and confidence charts

---

## 🧠 Model Details

### 1. Fruit Classification Model
- Trained on custom dataset
- Predicts fruit category

### 2. Condition Detection Model
- Classifies fruit condition:
  - Natural
  - Rotten
  - Artificial (Formalin-mixed)

### 3. Pre-trained Model (MobileNetV2)
- Used for initial validation of input image
- Ensures the uploaded image contains fruit

---

## ⚙️ Tech Stack
- **Frontend/UI:** Streamlit  
- **Backend:** Python  
- **Deep Learning:** TensorFlow / Keras  
- **Model:** MobileNetV2 + Custom CNN  
- **Libraries:** NumPy, OpenCV, PIL  

---

## 🔍 How It Works
1. User uploads an image  
2. MobileNetV2 checks if the image contains fruit  
3. Image is preprocessed (resize, normalize)  
4. Fruit type is predicted  
5. Fruit condition is predicted  
6. Results with confidence scores are displayed  

---

## 📊 Key Functionalities
- Image preprocessing and normalization  
- Dynamic class loading from dataset folders  
- Probability validation and threshold filtering  
- Visualization using bar charts  

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
