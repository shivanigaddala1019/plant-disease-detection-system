# 🌿 Plant Disease Detection System

## 📌 Overview
This project detects tomato leaf diseases using Deep Learning (CNN + MobileNet).

## 🧠 Tech Stack
- Frontend: HTML, CSS, JavaScript
- Backend: Flask (Python)
- ML: TensorFlow, Keras
- Dataset: PlantVillage + Real-world images

## 📂 Features
- Upload leaf image
- Predict disease
- Show confidence %
- Provide cause, solution, maintenance

## ⚙️ Setup Instructions

### 1. Clone repo
git clone https://github.com/shivanigaddala1019/plant-disease-detection-system.git
cd plant-disease-detection-system

### 2. Create virtual environment
python3.10 -m venv venv
source venv/bin/activate

### 3. Install dependencies
pip install -r requirements.txt

### 4. Run app
python app.py

Open: http://127.0.0.1:5000

## ⚠️ Note
- Dataset and model are not included due to size
- Train model using `train.py`

## 🚀 Future Improvements
- Better accuracy using EfficientNet
- Deploy on Render/Heroku
- Add mobile support
