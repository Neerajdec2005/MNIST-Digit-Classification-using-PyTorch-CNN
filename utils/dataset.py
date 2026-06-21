import struct
import numpy as np
import torch
from torch.utils.data import Dataset

class kaggleMNISTDataset(Dataset):
    def __init__(self, images_path, labels_path):
        with open(labels_path, 'rb') as lbpath:
            struct.unpack('>II', lbpath.read(8))
            self.labels= np.fromfile(lbpath, dtype=np.uint8)
        with open(images_path, 'rb') as imgpath:
            _, _, rows, cols = struct.unpack(">IIII", imgpath.read(16))
            self.images = np.fromfile(imgpath, dtype=np.uint8).reshape(len(self.labels), rows, cols)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0) / 255.0  # Normalize to [0, 1] and add channel dimension
        label = torch.tensor(label, dtype=torch.long)
        return image, label
        
