import tensorflow as tf
import numpy as np
from PIL import Image

from fastapi import FastAPI, UploadFile, File, HTTPException

# ==========================================
# LOAD MODEL
# ==========================================

print("Loading model...")

model = tf.keras.models.load_model("cats_vs_dogs_cnn.keras")

print("Model loaded successfully.")

IMG_HEIGHT = 128
IMG_WIDTH = 128

# IMPORTANT:
# TensorFlow assigns labels alphabetically
#
# cats = 0
# dogs = 1
#
CLASS_NAMES = ["cat", "dog"]

app = FastAPI()

# ==========================================
# PREPROCESS IMAGE
# ==========================================

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))

    # DO NOT divide by 255
    # The model already contains Rescaling(1./255)

    image = np.array(image).astype(np.float32)

    image = np.expand_dims(image, axis=0)

    return image

# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/")
def home():
    return {"message": "Cat vs Dog Classifier Running"}

# ==========================================
# PREDICTION
# ==========================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:
        image = Image.open(file.file)

        image_array = preprocess_image(image)

        prediction = model.predict(image_array, verbose=0)

        probability = float(prediction[0][0])

        print(f"Raw Prediction: {probability}")

        if probability >= 0.5:
            label = "dog"
            confidence = probability
        else:
            label = "cat"
            confidence = 1 - probability

        return {
            "prediction": label,
            "confidence": round(confidence * 100, 2),
            "raw_prediction": round(probability, 6)
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )