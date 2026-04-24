from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os

app = Flask(__name__)

model = tf.keras.models.load_model('models/model.keras')

# Load class mapping
with open('models/class_indices.json') as f:
    class_indices = json.load(f)

class_names = {v: k for k, v in class_indices.items()}

# 🌿 Disease info (MATCHED TO YOUR DATASET)
disease_info = {
    "Bacterial_spot": {
        "cause": "Bacterial infection in warm, wet conditions.",
        "solution": "Use copper sprays and remove infected leaves.",
        "maintenance": "Avoid overhead watering."
    },
    "Early_blight": {
        "cause": "Fungal disease (Alternaria solani).",
        "solution": "Apply fungicides.",
        "maintenance": "Keep leaves dry."
    },
    "Late_blight": {
        "cause": "Fungus (Phytophthora infestans).",
        "solution": "Use fungicides and remove plants.",
        "maintenance": "Avoid overwatering."
    },
    "Leaf_Mold": {
        "cause": "Fungus in high humidity.",
        "solution": "Improve ventilation and use fungicides.",
        "maintenance": "Reduce humidity."
    },
    "Septoria_leaf_spot": {
        "cause": "Fungal infection.",
        "solution": "Remove infected leaves.",
        "maintenance": "Avoid water splashing."
    },
    "Spider_mites Two-spotted_spider_mite": {
        "cause": "Spider mites in dry conditions.",
        "solution": "Use neem oil.",
        "maintenance": "Maintain humidity."
    },
    "Target_Spot": {
        "cause": "Fungal infection.",
        "solution": "Apply fungicides.",
        "maintenance": "Ensure airflow."
    },
    "Tomato_mosaic_virus": {
        "cause": "Viral infection.",
        "solution": "Remove infected plants.",
        "maintenance": "Disinfect tools."
    },
    "Tomato_Yellow_Leaf_Curl_Virus": {
        "cause": "Virus spread by whiteflies.",
        "solution": "Control whiteflies.",
        "maintenance": "Use resistant plants."
    },
    "powdery_mildew": {
        "cause": "Fungal infection.",
        "solution": "Use sulfur sprays.",
        "maintenance": "Increase sunlight."
    },
    "healthy": {
        "cause": "No disease.",
        "solution": "No treatment needed.",
        "maintenance": "Regular care."
    }
}

def preprocess(img):
    img = img.resize((224,224))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route('/', methods=['GET','POST'])
def index():
    prediction = None
    confidence = None
    prediction2 = None
    confidence2 = None
    cause = None
    solution = None
    maintenance = None
    image_path = None

    if request.method == 'POST':
        file = request.files['file']

        if file:
            path = os.path.join('static/uploads', file.filename)
            file.save(path)
            image_path = path

            img = Image.open(path).convert('RGB')
            img = preprocess(img)

            pred = model.predict(img)[0]

            top2 = pred.argsort()[-2:][::-1]

            raw1 = class_names[int(top2[0])]
            raw2 = class_names[int(top2[1])]

            confidence = round(pred[top2[0]]*100,2)
            confidence2 = round(pred[top2[1]]*100,2)

            prediction = raw1.replace('_',' ')
            prediction2 = raw2.replace('_',' ')

            # Confidence logic
            if confidence < 50:
                prediction = "Low confidence - Try clearer image"
            elif confidence < 70:
                prediction = "Maybe: " + prediction

            # Info
            info = disease_info.get(raw1, {})
            cause = info.get("cause","N/A")
            solution = info.get("solution","N/A")
            maintenance = info.get("maintenance","N/A")

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        prediction2=prediction2,
        confidence2=confidence2,
        cause=cause,
        solution=solution,
        maintenance=maintenance,
        image_path=image_path
    )

if __name__ == "__main__":
    app.run(debug=True)