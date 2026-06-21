import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1= nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1)
        self.conv2= nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv_dropout = nn.Dropout2d(0.50)
        self.fc_dropout = nn.Dropout(0.50)
        self.fc1= nn.Linear(128*7*7,128)
        self.fc2= nn.Linear(128,10)
    def forward(self, x):
        x= F.max_pool2d(F.relu(self.conv1(x)),2)
        x= F.max_pool2d(F.relu(self.conv2(x)),2)
        x = self.conv_dropout(x)
        x= x.view(-1, 128*7*7)
        x= F.relu(self.fc1(x))
        x = self.fc_dropout(x)
        x=self.fc2(x)
        return x
    