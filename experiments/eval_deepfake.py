# eval_deepfake.py
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np

# Path to dataset parent (must contain 'real' and 'fake' subfolders)
DATA_DIR = "deepfake_dataset"

# Model path
MODEL_PATH = "deepfake_resnet18.pth"

# Device (CPU)
device = torch.device("cpu")

# Transforms (must match training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Load dataset with same folder structure
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
print("Dataset class_to_idx mapping:", dataset.class_to_idx)
print("Total images:", len(dataset))

# DataLoader (no shuffling)
loader = DataLoader(dataset, batch_size=8, shuffle=False)

# Build model architecture (same as training)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# Inverse mapping: index -> class name
inv_map = {v: k for k, v in dataset.class_to_idx.items()}

y_true = []
y_pred = []
filenames = []

with torch.no_grad():
    for batch_idx, (inputs, labels) in enumerate(loader):
        outputs = model(inputs.to(device))
        _, preds = torch.max(outputs, 1)
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())

# Metrics
print("\n=== METRICS ===")
acc = accuracy_score(y_true, y_pred)
print("Accuracy:", acc)
print("\nClassification report:")
print(classification_report(y_true, y_pred, target_names=[inv_map[0], inv_map[1]]))

print("\nConfusion matrix (rows=true labels, cols=predicted labels):")
print(confusion_matrix(y_true, y_pred))

# Show some misclassified examples (first 20)
print("\nSample misclassifications (first 20):")
mis_count = 0
for idx, (true_label, pred_label) in enumerate(zip(y_true, y_pred)):
    if true_label != pred_label:
        # convert dataset index -> file path
        path, _ = dataset.samples[idx]
        print(f"  {path}  | true={inv_map[true_label]}  pred={inv_map[pred_label]}")
        mis_count += 1
        if mis_count >= 20:
            break

print(f"\nTotal misclassified: {sum(1 for t, p in zip(y_true, y_pred) if t != p)} / {len(y_true)}")