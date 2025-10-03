# test_deepfake.py
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# --- Config ---
MODEL_PATH = "deepfake_cnn.pth"   # file saved after training
TEST_IMAGES = [
    "deepfake_dataset/fake/1.jpg",
    "deepfake_dataset/real/23.png.jpg"
]

# --- Build the same model architecture used for training (ResNet18) ---
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)   # same final layer as training

# --- Load weights ---
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Make sure it exists in the project root.")
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
model.eval()

# --- Preprocessing (must match training) ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --- Prediction helper ---
def predict_image(img_path):
    if not os.path.exists(img_path):
        return f"ERROR: image not found: {img_path}"
    img = Image.open(img_path).convert("RGB")
    img_t = transform(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_t)
        _, predicted = torch.max(outputs, 1)
    # dataset.class_to_idx: {'fake': 0, 'real': 1}
    return "Fake Image ❌" if predicted.item() == 0 else "Real Image ✅"

# --- Run tests ---
for p in TEST_IMAGES:
    print(p, "->", predict_image(p))