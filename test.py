import os
import yaml
import sys
import torch
from torch.utils.data import DataLoader
from dataset import kaggleMNISTDataset
from model import SimpleCNN
with open("/kaggle/input/datasets/neeraj044/DM/config.yaml", "r") as f:
    config = yaml.safe_load(f)

BASE_PATH = config['paths']['base_path']
BATCH_SIZE = config['hyperparameters']['batch_size']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Testing on: {device}")

test_dataset = kaggleMNISTDataset(
    images_path=os.path.join(BASE_PATH, 't10k-images.idx3-ubyte'),
    labels_path=os.path.join(BASE_PATH, 't10k-labels.idx1-ubyte')
)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = SimpleCNN().to(device)

model.load_state_dict(torch.load("/kaggle/working/cnn_model_digits.pth", map_location=device))

model.eval() 

correct = 0
total = 0

print("Starting evaluation...")

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        
        # The Forward Pass
        outputs = model(images)
        
        _, predicted = torch.max(outputs.data, 1)
        
        total += labels.size(0) # Count total images processed
        correct += (predicted == labels).sum().item() # Count how many guesses were right

accuracy = 100 * correct / total
print(f"--- Final Test Accuracy: {accuracy:.2f}% ---")