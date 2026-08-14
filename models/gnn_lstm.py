import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):
        # x: (batch, nodes, in_features)
        # adj: (batch, nodes, nodes)
        support = torch.matmul(x, self.weight) # (batch, nodes, out_features)
        output = torch.bmm(adj, support)       # (batch, nodes, out_features)
        return output

class GNN_LSTM(nn.Module):
    """
    Dual-Stream GNN-LSTM Architecture.
    Nodes = 10 Price Levels. Features per node = 4.
    """
    def __init__(self, num_nodes=10, in_features=4, gnn_hidden=16, lstm_hidden=32, num_classes=1):
        super(GNN_LSTM, self).__init__()
        self.num_nodes = num_nodes
        self.in_features = in_features
        
        # Spatial Stream: Dense GCN
        self.gcn1 = GCNLayer(in_features, gnn_hidden)
        self.gcn2 = GCNLayer(gnn_hidden, gnn_hidden)
        
        # Temporal Stream: LSTM
        self.lstm = nn.LSTM(num_nodes * gnn_hidden, lstm_hidden, batch_first=True)
        
        self.fc1 = nn.Linear(lstm_hidden, 16)
        self.fc2 = nn.Linear(16, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, adj):
        # x: (batch, window, num_nodes, features)
        # adj: (batch, num_nodes, num_nodes) pre-computed correlation adjacency
        batch_size, window, num_nodes, features = x.size()
        
        # Add self loops and normalize the pre-computed adjacency matrix
        I = torch.eye(num_nodes, device=x.device).unsqueeze(0).expand(batch_size, -1, -1)
        A_tilde = adj + I
        
        # Degree matrix
        D_tilde = torch.sum(torch.abs(A_tilde), dim=2) + 1e-8
        D_tilde_inv_sqrt = torch.pow(D_tilde, -0.5)
        D_matrix = torch.diag_embed(D_tilde_inv_sqrt)
        
        # Normalized adjacency
        A_norm = torch.bmm(torch.bmm(D_matrix, A_tilde), D_matrix)
        
        lstm_inputs = []
        
        for t in range(window):
            x_t = x[:, t, :, :] # (batch, nodes, features)
            
            # GCN using the fixed topology for this window
            h1 = F.relu(self.gcn1(x_t, A_norm))
            h2 = F.relu(self.gcn2(h1, A_norm))
            
            # Flatten for LSTM
            h_flat = h2.view(batch_size, -1)
            lstm_inputs.append(h_flat)
            
        # Temporal Stream
        lstm_in = torch.stack(lstm_inputs, dim=1) # (batch, window, nodes * gnn_hidden)
        out, _ = self.lstm(lstm_in)
        out = out[:, -1, :] # Last state
        
        # Classification
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out
