import numpy as np
import pandas as pd
import os
import torch
from torch.utils.data import Dataset, DataLoader

class FI2010Dataset(Dataset):
    def __init__(self, file_path, window_size=50, limit_samples=None, stride=5):
        self.window_size = window_size
        self.stride = stride
        
        # Read the raw txt file
        # FI-2010 structure: 144 features, followed by labels for different horizons
        try:
            if limit_samples:
                data = pd.read_csv(file_path, sep=r'\s+', header=None, usecols=range(0, limit_samples)).values
            else:
                data = pd.read_csv(file_path, sep=r'\s+', header=None).values
        except Exception as e:
            # Fallback if there's any parsing issue
            data = np.loadtxt(file_path)
            if limit_samples:
                data = data[:, :limit_samples]
            
        # The provided dataset has columns as events, we need rows as events
        data = data.T 
            
        # Features: first 40 columns represent the 10 levels of the limit order book 
        # (Ask Price, Ask Volume, Bid Price, Bid Volume) * 10
        raw_features = data[:, :40]
        
        # Z-score normalization
        self.features = (raw_features - np.mean(raw_features, axis=0)) / (np.std(raw_features, axis=0) + 1e-8)
        
        # Target: horizon 1 (column 144 in 0-indexed)
        # 1: Up, 2: Down, 3: Stationary
        # We want Classification: Stable (0) vs Volatile (1).
        # We map: 3 -> 0 (Stable), 1 or 2 -> 1 (Volatile)
        raw_labels = data[:, 144]
        self.labels = np.where(raw_labels == 3, 0, 1).astype(np.float32)
        
        print(f"Loaded {len(self.labels)} events. Class distribution: Stable(0)={np.sum(self.labels==0)}, Volatile(1)={np.sum(self.labels==1)}")

    def __len__(self):
        return (len(self.labels) - self.window_size) // self.stride

    def __getitem__(self, idx):
        # Temporal window with stride
        actual_idx = idx * self.stride
        x_window = self.features[actual_idx : actual_idx + self.window_size] # (window, 40)
        y_label = self.labels[actual_idx + self.window_size]
        
        # For GNN, we treat the 10 price levels as nodes. 4 features per node (Bid/Ask Price/Volume)
        # Reshape to (window, 10, 4)
        x_graph = x_window.reshape(self.window_size, 10, 4)
        
        # Pre-compute Adjacency Matrix outside autograd
        with torch.no_grad():
            x_tensor = torch.tensor(x_window, dtype=torch.float32)
            # Pearson correlation across the 40 features
            std = torch.std(x_tensor, dim=0, keepdim=True)
            x_norm = (x_tensor - torch.mean(x_tensor, dim=0, keepdim=True)) / (std + 1e-8)
            corr_matrix = (x_norm.T @ x_norm) / (self.window_size - 1)
            
            # Apply hard threshold to eliminate noisy edges
            adj_matrix = torch.where(torch.abs(corr_matrix) > 0.5, corr_matrix, torch.tensor(0.0))
            
            # Since GNN nodes = 10, we want a 10x10 adjacency. 
            # We can average the 40x40 to 10x10.
            adj_matrix_10 = adj_matrix.reshape(10, 4, 10, 4).mean(dim=(1, 3))
        
        return {
            'multi_asset': torch.tensor(x_graph, dtype=torch.float32),
            'single_asset': torch.tensor(x_window, dtype=torch.float32),
            'adj_matrix': adj_matrix_10,
            'label': torch.tensor([y_label], dtype=torch.float32) # Shape (1,) for BCE
        }

def get_dataloaders(data_dir, batch_size=32, window_size=50):
    train_path = os.path.join(data_dir, 'Train_Dst_NoAuction_DecPre_CF_7.txt')
    test_path = os.path.join(data_dir, 'Test_Dst_NoAuction_DecPre_CF_7.txt')
    
    # Use 20000 for train, 4000 for test, with stride=5 to compress events
    train_dataset = FI2010Dataset(train_path, window_size=window_size, limit_samples=20000, stride=5)
    test_dataset = FI2010Dataset(test_path, window_size=window_size, limit_samples=4000, stride=5)
    
    # Set fixed pos_weight > 1.0 to aggressively penalize missed crashes
    pos_weight = torch.tensor([2.33], dtype=torch.float32)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, pos_weight
