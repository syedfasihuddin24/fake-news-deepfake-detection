import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# Load pretrained ResNet18
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Replace final layer for binary classification (real=0, fake=1)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)

# For now we keep random weights in last layer
# Later we will fine-tune on a deepfake dataset
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img_t = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_t)
        _, predicted = torch.max(outputs, 1)

    return "Fake Image 😡" if predicted.item() == 1 else "Real Image ✅"

if __name__ == "__main__":
    test_img = "test.jpg"  # replace with any local image path
    print(predict_image(test_img))