import os

real_dir = "deepfake_dataset/real"

if not os.path.exists(real_dir):
    print("❌ Folder not found:", real_dir)
else:
    print("✅ Files inside", real_dir)
    for i, f in enumerate(os.listdir(real_dir)):
        print(i, f)