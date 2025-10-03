from torchvision import datasets, transforms

# Create a tiny transform (we only need the dataset object to read class mapping)
transform = transforms.Compose([transforms.Resize((224,224))])

# Point to the parent folder that contains 'real/' and 'fake/'
dataset = datasets.ImageFolder("deepfake_dataset", transform=transform)

# Print the mapping of class name -> numeric index
print("class_to_idx mapping:", dataset.class_to_idx)