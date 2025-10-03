from datasets import load_dataset
import os
import shutil

# Load dataset (100k-faces from Hugging Face)
dataset = load_dataset("ashraq/100k-faces", split="train")

# Create fake folder
os.makedirs("deepfake_dataset/fake", exist_ok=True)

# Save first 200 fake faces
for i, example in enumerate(dataset):
    if i >= 200:  # limit to 200 images
        break
    img_path = f"deepfake_dataset/fake/fake_{i}.jpg"
    with open(img_path, "wb") as f:
        f.write(example["image"].tobytes())

print("✅ 200 fake images saved in deepfake_dataset/fake/")