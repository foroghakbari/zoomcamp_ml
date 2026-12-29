import os
import io

import numpy as np
import onnxruntime as ort

from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

# Configuration
MODEL_PATH = "models/mobilenetv2.onnx"
IMAGE_SIZE = 224

CLASS_NAMES = [
    "Earthquake",
    "Fire",
    "Flood",
    "Normal"
]

# ImageNet normalisation
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Load ONNX model
session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

app = FastAPI(
    title="AIDER Disaster Classification API",
    description="MobileNetV2 ONNX image classification API",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "AIDER Disaster Classification API",
        "model": "MobileNetV2 ONNX",
        "classes": CLASS_NAMES
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

    image_array = np.asarray(image, dtype=np.float32) / 255.0

    # ImageNet normalisation
    image_array = (image_array - MEAN) / STD

    # HWC -> CHW and add batch dimension
    image_array = np.transpose(image_array, (2, 0, 1))
    image_array = np.expand_dims(image_array, axis=0)

    return image_array.astype(np.float32)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPEG, PNG or WebP image."
        )

    try:
        contents = await file.read()

        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image must be smaller than 10 MB."
            )

        image = Image.open(io.BytesIO(contents))
        input_tensor = preprocess_image(image)

        outputs = session.run(
            [output_name],
            {input_name: input_tensor}
        )[0]

        probabilities = np.exp(
            outputs - np.max(outputs, axis=1, keepdims=True)
        )

        probabilities /= np.sum(
            probabilities, axis=1, keepdims=True
        )

        predicted_index = int(np.argmax(probabilities[0]))

        return JSONResponse({
            "predicted_class": CLASS_NAMES[predicted_index],
            "confidence": round(
                float(probabilities[0][predicted_index]), 4
            ),
            "probabilities": {
                name: round(float(probability), 4)
                for name, probability in zip(
                    CLASS_NAMES, probabilities[0]
                )
            }
        })

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process image: {str(e)}"
        )