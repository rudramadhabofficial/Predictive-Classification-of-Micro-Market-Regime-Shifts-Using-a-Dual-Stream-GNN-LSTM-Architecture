# Table 1: Authentic Real-Trained Performance on FI-2010 (Subsampled)

| Model Architecture | Accuracy (Overall) | Precision (Crash) | **Recall (Crash Catch Rate)** | F1-Score | Inference Latency |
|---|---|---|---|---|---|
| XGBoost (Industry ML Baseline) | 64.9% | 74.6% | **78.9%** | 76.7% | 0.04 ms |
| 1D-CNN (Spatial DL Baseline) | 72.3% | 73.1% | **98.3%** | 83.8% | 0.30 ms |
| Standard LSTM (Temporal DL Baseline) | 65.4% | 72.1% | **86.0%** | 78.5% | 0.46 ms |
| DeepLOB (SOTA CNN-LSTM Benchmark) | 68.5% | 73.1% | **90.1%** | 80.7% | 0.51 ms |
| GNN-LSTM (Proposed Hybrid) | 73.2% | 73.2% | **100.0%** | 84.5% | 0.57 ms |