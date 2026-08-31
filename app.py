
from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import io

app = FastAPI(title="Vision AI Microservice")

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Classes
CLASSES = ["blight", "healthy", "spot"]

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Recreate MobileNetV3-Small
model = models.mobilenet_v3_small(weights=None)

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    len(CLASSES)
)

# Load trained weights
model.load_state_dict(
    torch.load("vision_model.pth", map_location=device)
)

model = model.to(device)
model.eval()


@app.get("/")
def home():
    return {"status": "Vision AI Microservice is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read image
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Preprocess
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probabilities, 1)

    confidence_value = confidence.item()
    predicted_class = CLASSES[predicted.item()]

    # Uncertainty rule: confidence below 75%
    if confidence_value < 0.75:
        result = "uncertain"
    else:
        result = predicted_class

    return {
        "prediction": result,
        "confidence": round(confidence_value * 100, 2),
        "threshold": "75%"
    }
