import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN1D(nn.Module):
    def __init__(self, in_channels=40, num_classes=1):
        super(CNN1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.fc = nn.Linear(384, num_classes) # shape after 2 maxpools on window_size=50

    def forward(self, x):
        # x shape: (batch, window, features) -> need (batch, channels, length)
        x = x.transpose(1, 2)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class StandardLSTM(nn.Module):
    def __init__(self, input_size=40, hidden_size=64, num_layers=2, num_classes=1):
        super(StandardLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :] # Take last time step
        out = self.fc(out)
        return out

class DeepLOB(nn.Module):
    """
    Standard DeepLOB architecture: CNN followed by Inception modules, then LSTM.
    Simplified version for this implementation.
    """
    def __init__(self, num_classes=1):
        super(DeepLOB, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(1, 2), stride=(1, 2))
        self.conv2 = nn.Conv2d(16, 16, kernel_size=(4, 1))
        self.conv3 = nn.Conv2d(16, 16, kernel_size=(4, 1))
        
        # simplified inception
        self.inception = nn.Conv2d(16, 32, kernel_size=(1, 1))
        
        self.lstm = nn.LSTM(32 * 20, 64, batch_first=True) # 20 is resulting feature dim
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: (batch, window, features)
        # DeepLOB expects (batch, 1, window, features)
        x = x.unsqueeze(1)
        x = F.leaky_relu(self.conv1(x))
        x = F.leaky_relu(self.conv2(x))
        x = F.leaky_relu(self.conv3(x))
        x = F.leaky_relu(self.inception(x))
        
        # reshape for LSTM
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(x.size(0), x.size(1), -1)
        
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out
