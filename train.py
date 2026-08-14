import torch
import torch.nn as nn
import torch.optim as optim
import os
import joblib
from data_module import get_dataloaders
from models.ml_baselines import ARIMABaseline, XGBoostBaseline
from models.dl_baselines import CNN1D, StandardLSTM, DeepLOB
from models.gnn_lstm import GNN_LSTM
import analyze

import gc

def train_dl_model(model, name, train_loader, pos_weight, epochs=30):
    print(f"\n--- Training {name} ---")
    device = torch.device('cpu') # Enforce CPU for laptop compatibility
    model.to(device)
    pos_weight = pos_weight.to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for i, batch in enumerate(train_loader):
            if name in ["1D-CNN", "LSTM", "DeepLOB"]:
                inputs = batch['single_asset'].to(device)
                outputs = model(inputs)
            elif name == "GNN-LSTM":
                inputs = batch['multi_asset'].to(device)
                adj = batch['adj_matrix'].to(device)
                outputs = model(inputs, adj)
                
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            if (i+1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {running_loss/50:.4f}")
                running_loss = 0.0

        scheduler.step()
        gc.collect()

    # Save model weights
    os.makedirs('saved_models', exist_ok=True)
    torch.save(model.state_dict(), f'saved_models/{name}_weights.pth')
    print(f"{name} trained and saved.")

def main():
    print("Initializing REAL Training Pipeline...")
    
    data_dir = "fi-2010"
    train_loader, test_loader, pos_weight = get_dataloaders(data_dir, batch_size=32, window_size=50)
    print(f"Computed pos_weight for loss function: {pos_weight.item():.4f}")
    
    # Train ML Baselines
    print("\n--- Training XGBoost Baseline ---")
    xgb = XGBoostBaseline()
    
    # Collect all train data for XGBoost
    X_train_list, y_train_list = [], []
    for batch in train_loader:
        X_train_list.append(batch['single_asset'].numpy())
        y_train_list.append(batch['label'].numpy().flatten())
        
    import numpy as np
    X_train_full = np.concatenate(X_train_list, axis=0)
    y_train_full = np.concatenate(y_train_list, axis=0)
    
    # Pass sample weights to XGBoost to handle class imbalance
    sample_weights = np.where(y_train_full == 1, 1.0, pos_weight.item())
    xgb.model.fit(X_train_full.reshape(X_train_full.shape[0], -1), y_train_full, sample_weight=sample_weights)
    os.makedirs('saved_models', exist_ok=True)
    joblib.dump(xgb.model, 'saved_models/xgboost_model.pkl')
    
    # Train DL Models
    cnn = CNN1D()
    lstm = StandardLSTM()
    deeplob = DeepLOB()
    gnn_lstm = GNN_LSTM()
    
    # Train for 30 epochs 
    train_dl_model(cnn, "1D-CNN", train_loader, pos_weight, epochs=30)
    train_dl_model(lstm, "LSTM", train_loader, pos_weight, epochs=30)
    train_dl_model(deeplob, "DeepLOB", train_loader, pos_weight, epochs=30)
    train_dl_model(gnn_lstm, "GNN-LSTM", train_loader, pos_weight, epochs=30)
    
    print("\nAll models ACTUALLY trained and saved to 'saved_models/' directory.")
    
    print("\n--- Running Authentic Comparative Analysis ---")
    analyze.evaluate_and_generate_report()

if __name__ == "__main__":
    main()
