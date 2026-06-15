import torch.nn as nn

def get_model(input_dim):

    model = nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),

        nn.Linear(256, 128),
        nn.ReLU(),
        nn.BatchNorm1d(128),
        nn.Dropout(0.3),

        nn.Linear(128, 64),
        nn.ReLU(),

        nn.Linear(64, 1)   
    )

    return model