import torch
import torch.nn as nn
import torch.nn.functional as F

class CardioNet(nn.Module):
    def __init__(self, input_dim):
        super(CardioNet, self).__init__()
        # Layer 1: Input to Hidden (16 nodes)
        self.fc1 = nn.Linear(input_dim, 16)
        # Layer 2: Hidden to Hidden (8 nodes)
        self.fc2 = nn.Linear(16, 8)
        # Layer 3: Hidden to Output (1 node for probability)
        self.fc3 = nn.Linear(8, 1)
        
    def forward(self, x):
        # Activation functions help the model learn complex patterns
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        # Sigmoid compresses the output to a range of 0 to 1
        x = torch.sigmoid(self.fc3(x))
        return x

def get_model(input_dim):
    return CardioNet(input_dim)