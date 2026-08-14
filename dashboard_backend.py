import os
import json
import time
import asyncio
import sqlite3
import torch
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from torch.utils.data import DataLoader
from xgboost import XGBClassifier

from models.dl_baselines import CNN1D, StandardLSTM, DeepLOB
from models.gnn_lstm import GNN_LSTM
from data_module import FI2010Dataset

app = FastAPI()

# Allow CORS for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Setup SQLite Database for logging
DB_PATH = 'dashboard_logs.db'
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS inferences (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            true_label INTEGER,
            xgboost_pred INTEGER,
            cnn_pred INTEGER,
            lstm_pred INTEGER,
            deeplob_pred INTEGER,
            gnnlstm_pred INTEGER
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# 2. Load Models and Weights
device = torch.device('cpu')
print("Loading Models...")
cnn = CNN1D().to(device)
cnn.load_state_dict(torch.load('saved_models/1D-CNN_weights.pth', map_location=device, weights_only=True))
cnn.eval()

lstm = StandardLSTM().to(device)
lstm.load_state_dict(torch.load('saved_models/LSTM_weights.pth', map_location=device, weights_only=True))
lstm.eval()

deeplob = DeepLOB().to(device)
deeplob.load_state_dict(torch.load('saved_models/DeepLOB_weights.pth', map_location=device, weights_only=True))
deeplob.eval()

gnn_lstm = GNN_LSTM().to(device)
gnn_lstm.load_state_dict(torch.load('saved_models/GNN-LSTM_weights.pth', map_location=device, weights_only=True))
gnn_lstm.eval()

print("Training XGBoost Baseline...")
train_path = os.path.join('fi-2010', 'Train_Dst_NoAuction_DecPre_CF_7.txt')
train_dataset = FI2010Dataset(train_path, window_size=50, limit_samples=20000, stride=5)
train_loader_xgb = DataLoader(train_dataset, batch_size=200, shuffle=False)

X_train_list, y_train_list = [], []
for batch in train_loader_xgb:
    X_train_list.append(batch['single_asset'].numpy())
    y_train_list.append(batch['label'].numpy().flatten())
X_train = np.concatenate(X_train_list, axis=0)
y_train = np.concatenate(y_train_list, axis=0)

xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_train.reshape(X_train.shape[0], -1), y_train)
print("Models Loaded.")

# 3. Load Dataset
print("Loading Dataset...")
test_path = os.path.join('fi-2010', 'Test_Dst_NoAuction_DecPre_CF_7.txt')
# Use limit_samples to 4000 to match testing
test_dataset = FI2010Dataset(test_path, window_size=50, limit_samples=4000, stride=5)
# We will use batch_size=1 to simulate sequential tick data
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
dataloader_iter = iter(test_loader)
print("Dataset Loaded.")

# Metrics Tracking
running_stats = {
    'XGBoost': {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0},
    '1D-CNN': {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0},
    'LSTM': {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0},
    'DeepLOB': {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0},
    'GNN-LSTM': {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0},
}

def update_stats(model_name, pred, true):
    if pred == 1 and true == 1:
        running_stats[model_name]['TP'] += 1
    elif pred == 1 and true == 0:
        running_stats[model_name]['FP'] += 1
    elif pred == 0 and true == 0:
        running_stats[model_name]['TN'] += 1
    elif pred == 0 and true == 1:
        running_stats[model_name]['FN'] += 1

def calc_metrics(model_name):
    s = running_stats[model_name]
    tp, fp, tn, fn = s['TP'], s['FP'], s['TN'], s['FN']
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    return {
        "accuracy": round(accuracy * 100, 2),
        "recall": round(recall * 100, 2),
        "f1": round(f1 * 100, 2)
    }

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    global dataloader_iter
    
    try:
        while True:
            try:
                batch = next(dataloader_iter)
            except StopIteration:
                print("End of dataset reached. Restarting iterator...")
                dataloader_iter = iter(test_loader)
                batch = next(dataloader_iter)
            
            # Unpack
            single_asset = batch['single_asset'].to(device) # (1, 50, 40)
            multi_asset = batch['multi_asset'].to(device)   # (1, 50, 10, 4)
            adj = batch['adj_matrix'].to(device)            # (1, 10, 10)
            label = int(batch['label'].item())
            
            # LOB Data (we'll extract the very last step in the window for display)
            # shape of single_asset: (1, 50, 40)
            last_lob_state = single_asset[0, -1, :].cpu().numpy().tolist()
            
            # Predict
            with torch.no_grad():
                # XGBoost
                xgb_in = single_asset.view(1, -1).cpu().numpy()
                xgb_pred = int(xgb.predict(xgb_in)[0])
                
                # CNN
                cnn_out = torch.sigmoid(cnn(single_asset)).item()
                cnn_pred = 1 if cnn_out > 0.5 else 0
                
                # LSTM
                lstm_out = torch.sigmoid(lstm(single_asset)).item()
                lstm_pred = 1 if lstm_out > 0.5 else 0
                
                # DeepLOB
                deeplob_out = torch.sigmoid(deeplob(single_asset)).item()
                deeplob_pred = 1 if deeplob_out > 0.5 else 0
                
                # GNN-LSTM
                gnn_out = torch.sigmoid(gnn_lstm(multi_asset, adj)).item()
                gnn_pred = 1 if gnn_out > 0.5 else 0
            
            # Update Stats
            update_stats('XGBoost', xgb_pred, label)
            update_stats('1D-CNN', cnn_pred, label)
            update_stats('LSTM', lstm_pred, label)
            update_stats('DeepLOB', deeplob_pred, label)
            update_stats('GNN-LSTM', gnn_pred, label)
            
            # Log to SQLite
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO inferences (true_label, xgboost_pred, cnn_pred, lstm_pred, deeplob_pred, gnnlstm_pred)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (label, xgb_pred, cnn_pred, lstm_pred, deeplob_pred, gnn_pred))
            conn.commit()
            conn.close()
            
            # Compile Payload
            payload = {
                "lob_data": last_lob_state,
                "label": label,
                "predictions": {
                    "XGBoost": xgb_pred,
                    "1D-CNN": cnn_pred,
                    "LSTM": lstm_pred,
                    "DeepLOB": deeplob_pred,
                    "GNN-LSTM": gnn_pred
                },
                "metrics": {
                    "XGBoost": calc_metrics("XGBoost"),
                    "1D-CNN": calc_metrics("1D-CNN"),
                    "LSTM": calc_metrics("LSTM"),
                    "DeepLOB": calc_metrics("DeepLOB"),
                    "GNN-LSTM": calc_metrics("GNN-LSTM")
                },
                # Flatten the 10x10 adjacency matrix to list of lists for easy JSON
                "adj_matrix": adj[0].cpu().numpy().tolist()
            }
            
            await websocket.send_json(payload)
            await asyncio.sleep(0.5) # Simulate 500ms tick delay
            
    except Exception as e:
        print(f"WebSocket Error: {e}")

if __name__ == "__main__":
    import uvicorn
    print("Starting Dashboard Backend Server on ws://localhost:8000/ws")
    uvicorn.run(app, host="0.0.0.0", port=8000)
