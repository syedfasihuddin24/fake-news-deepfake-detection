import os

real_path = "deepfake_dataset/real"
fake_path = "deepfake_dataset/fake"

print("✅ Real images:", os.listdir(real_path))
print("✅ Fake images:", os.listdir(fake_path))