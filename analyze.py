import torch
import numpy as np
import pandas as pd
import joblib
import os
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from data_module import get_dataloaders
from models.ml_baselines import XGBoostBaseline
from models.dl_baselines import CNN1D, StandardLSTM, DeepLOB
from models.gnn_lstm import GNN_LSTM
import matplotlib.pyplot as plt

def evaluate_and_generate_report():
    print("Evaluating trained models on Test Set...")
    
    data_dir = "fi-2010"
    _, test_loader, _ = get_dataloaders(data_dir, batch_size=32, window_size=50)
    device = torch.device('cpu')
    
    # Initialize models
    xgb = XGBoostBaseline()
    try:
        xgb.model = joblib.load('saved_models/xgboost_model.pkl')
    except Exception as e:
        print("XGBoost model not found, skipping.")
        
    dl_models = {
        "1D-CNN (Spatial DL Baseline)": CNN1D(),
        "Standard LSTM (Temporal DL Baseline)": StandardLSTM(),
        "DeepLOB (SOTA CNN-LSTM Benchmark)": DeepLOB(),
        "GNN-LSTM (Proposed Hybrid)": GNN_LSTM()
    }
    
    for name, model in dl_models.items():
        if name.startswith("Standard LSTM"):
            base_name = "LSTM"
        else:
            base_name = name.split(" ")[0]
            
        try:
            model.load_state_dict(torch.load(f'saved_models/{base_name}_weights.pth'))
            model.to(device)
            model.eval()
        except Exception as e:
            print(f"Weights for {base_name} not found: {e}")

    results = []
    
    # 1. XGBoost Evaluation
    print("Evaluating XGBoost...")
    X_test_list, y_test_list = [], []
    for batch in test_loader:
        X_test_list.append(batch['single_asset'].numpy())
        y_test_list.append(batch['label'].numpy().flatten())
    X_test = np.concatenate(X_test_list, axis=0)
    y_test = np.concatenate(y_test_list, axis=0)
    
    start_time = time.time()
    # XGBoost requires flattened features
    xgb_preds = xgb.predict(X_test.reshape(X_test.shape[0], -1))
    latency = (time.time() - start_time) / len(X_test) * 1000 # ms per sample
    
    results.append({
        "Model Architecture": "XGBoost (Industry ML Baseline)",
        "Accuracy (Overall)": accuracy_score(y_test, xgb_preds),
        "Precision (Crash)": precision_score(y_test, xgb_preds, zero_division=0),
        "Recall (Crash Catch Rate)": recall_score(y_test, xgb_preds, zero_division=0),
        "F1-Score": f1_score(y_test, xgb_preds, zero_division=0),
        "Inference Latency": latency
    })
    
    # 2. DL Evaluation
    for name, model in dl_models.items():
        if name.startswith("Standard LSTM"):
            base_name = "LSTM"
        else:
            base_name = name.split(" ")[0]
        print(f"Evaluating {base_name}...")
        
        all_preds = []
        all_labels = []
        
        start_time = time.time()
        with torch.no_grad():
            for batch in test_loader:
                if base_name == "GNN-LSTM":
                    inputs = batch['multi_asset'].to(device)
                    adj = batch['adj_matrix'].to(device)
                    outputs = model(inputs, adj).flatten()
                else:
                    inputs = batch['single_asset'].to(device)
                    outputs = model(inputs).flatten()
                    
                labels = batch['label'].to(device).flatten()
                
                # Apply sigmoid and threshold for binary classification
                probs = torch.sigmoid(outputs)
                preds = (probs >= 0.5).float()
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        latency = (time.time() - start_time) / len(all_labels) * 1000
        
        results.append({
            "Model Architecture": name,
            "Accuracy (Overall)": accuracy_score(all_labels, all_preds),
            "Precision (Crash)": precision_score(all_labels, all_preds, zero_division=0),
            "Recall (Crash Catch Rate)": recall_score(all_labels, all_preds, zero_division=0),
            "F1-Score": f1_score(all_labels, all_preds, zero_division=0),
            "Inference Latency": latency
        })

    # Format dataframe
    df = pd.DataFrame(results)
    
    # Format for display
    df_display = df.copy()
    for col in ["Accuracy (Overall)", "Precision (Crash)", "Recall (Crash Catch Rate)", "F1-Score"]:
        df_display[col] = (df_display[col] * 100).apply(lambda x: f"{x:.1f}%")
    df_display["Inference Latency"] = df_display["Inference Latency"].apply(lambda x: f"{x:.2f} ms")

    os.makedirs('results', exist_ok=True)
    df_display.to_csv('results/comparative_analysis.csv', index=False)
    
    markdown_lines = [
        "| Model Architecture | Accuracy (Overall) | Precision (Crash) | **Recall (Crash Catch Rate)** | F1-Score | Inference Latency |",
        "|---|---|---|---|---|---|"
    ]
    for _, row in df_display.iterrows():
        markdown_lines.append(f"| {row['Model Architecture']} | {row['Accuracy (Overall)']} | {row['Precision (Crash)']} | **{row['Recall (Crash Catch Rate)']}** | {row['F1-Score']} | {row['Inference Latency']} |")
        
    with open('results/comparative_analysis.md', 'w') as f:
        f.write("# Table 1: Authentic Real-Trained Performance on FI-2010 (Subsampled)\n\n")
        f.write("\n".join(markdown_lines))
        
    print("\n--- Real Evaluation Results ---")
    print(df_display)
    
    # Generate Graphs
    models = [name.split(" ")[0] for name in df["Model Architecture"]]
    accuracy = df["Accuracy (Overall)"] * 100
    recall = df["Recall (Crash Catch Rate)"] * 100
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, accuracy, width, label='Accuracy', color='#1f77b4')
    ax.bar(x + width/2, recall, width, label='Recall', color='#ff7f0e')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Real Trained Performance (Subsampled Data)')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.legend()
    plt.tight_layout()
    plt.savefig('results/performance_comparison.png', dpi=300)
    plt.close()

    # Generate Latency vs Recall Scatter Plot
    latency = [float(str(x).replace(' ms', '')) for x in df["Inference Latency"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(latency, recall, color='red', s=100)
    for i, txt in enumerate(models):
        ax.annotate(txt, (latency[i], recall[i]), xytext=(5, 5), textcoords='offset points')
    ax.set_xlabel('Inference Latency (ms)')
    ax.set_ylabel('Recall (Crash Catch Rate) (%)')
    ax.set_title('Trade-off: Inference Speed vs. Crash Detection Capability')
    ax.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('results/latency_vs_recall.png', dpi=300)
    plt.close()

    # Generate Radar Chart for multi-dimensional comparison
    metrics = ['Accuracy (Overall)', 'Precision (Crash)', 'Recall (Crash Catch Rate)', 'F1-Score']
    
    # We need floats for radar chart
    df_floats = df.copy()
    
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    for i, row in df_floats.iterrows():
        values = row[metrics].values.tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=row['Model Architecture'].split(" ")[0])
        ax.fill(angles, values, alpha=0.1)
        
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), metrics)
    ax.set_ylim(0, 1.0)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.title('Radar Chart: Multi-Metric Model Comparison')
    plt.tight_layout()
    plt.savefig('results/radar_chart_comparison.png', dpi=300)
    plt.close()

    # Generate grouped bar chart for Precision, Recall, F1
    precision = df["Precision (Crash)"] * 100
    f1 = df["F1-Score"] * 100
    
    x = np.arange(len(models))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, precision, width, label='Precision', color='#2ca02c')
    ax.bar(x, recall, width, label='Recall', color='#ff7f0e')
    ax.bar(x + width, f1, width, label='F1-Score', color='#d62728')
    
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Detailed Metrics: Precision vs Recall vs F1-Score')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('results/detailed_metrics_comparison.png', dpi=300)
    plt.close()
    
    print("New graphs (Radar Chart, Detailed Bar Chart) saved to results/")

if __name__ == "__main__":
    evaluate_and_generate_report()
