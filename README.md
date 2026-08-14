# Predictive Classification of Micro-Market Regime Shifts Using a Dual-Stream GNN-LSTM Architecture

> Developing a Dual-Stream Graph Neural Network-Long Short-Term Memory (GNN-LSTM) architecture to predict micro-market regime shifts and sudden volatility spikes[cite: 1].

## 📖 Abstract
The accurate prediction of sudden volatility spikes and micro-market regime shifts remains a critical challenge in quantitative finance[cite: 1]. Traditional statistical methods (e.g., ARIMA) and standalone deep learning architectures (e.g., CNNs, LSTMs) typically predict absolute price movements for individual assets in isolation, failing to capture the systemic, cross-asset contagion that precedes severe market volatility[cite: 1]. 

To address this limitation, this project proposes a novel Dual-Stream GNN-LSTM architecture that classifies impending market regimes by mapping real-time topological dependencies and translating spatial contagion into temporal volatility forecasting[cite: 1]. By prioritizing 100% crash detection recall, this hybrid model provides a robust, noise-resistant framework for algorithmic risk management and automated trading systems[cite: 1].

---

## 🧠 Architecture Overview

Our proposed architecture completely shifts the paradigm from chaotic price regression to discrete state classification (Stable vs. High Volatility)[cite: 1].

### 1. The Spatial Stream (Graph Convolutional Network - GCN)
* **Dynamic Graph Generation:** We treat 10 Limit Order Book (LOB) levels as nodes and compute real-time Pearson correlation matrices inside a `torch.no_grad()` block to map structural market stress[cite: 1]. 
* **Formula:** $r_{xy} = \frac{\sum(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum(x_i - \bar{x})^2 \sum(y_i - \bar{y})^2}}$[cite: 1].
* **Adjacency Thresholding:** We apply a strict mathematical cutoff (`abs(corr) > 0.5`) to zero-out weak connections, creating a sparse matrix that isolates only the strongest topological signals[cite: 1].
* **GCN Forward Pass:** $H^{(l+1)} = \sigma( \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} H^{(l)} W^{(l)} )$[cite: 1].

### 2. The Temporal Stream (Long Short-Term Memory - LSTM)
* The spatial embeddings from the GCN are flattened and fed into an LSTM sequence over the time window[cite: 1]. 
* The LSTM learns how the market's stress topology shifts over time (momentum)[cite: 1].
* **Classification Head:** A fully connected Linear layer applies a Sigmoid activation to output a binary probability (Crash vs. Stable)[cite: 1].

---

## 📊 Dataset & Preprocessing

This study utilizes the **FI-2010 Dataset**, a widely recognized academic benchmark containing tick-level LOB data extracted from the Helsinki Exchange[cite: 1].

* **Feature Engineering:** Extracted the first 40 raw spatial features (Top 10 levels of Bid/Ask Prices and Volumes)[cite: 1].
* **Target Remapping:** Converted the original 3-class target into a binary regime classification task:
  * **Class 0 (Stable Regime):** Standard market momentum[cite: 1].
  * **Class 1 (Crash / High Volatility):** Severe directional anomalies[cite: 1].
* **Z-Score Normalization:** Applied $z = \frac{x - \mu}{\sigma}$ to prevent gradient explosion[cite: 1].
* **Temporal Downsampling:** Applied a sliding window with a temporal stride of 5 to filter high-frequency microsecond noise and compress data into highly informative, contiguous macro-events (preventing memory bloat)[cite: 1].

---

## 🚀 Training Methodology

To combat the heavy class imbalance typical of financial datasets, we implemented **Asymmetric Loss Calibration**[cite: 1].
* **Loss Function:** `nn.BCEWithLogitsLoss(pos_weight=2.33)` Heavily penalizes False Negatives (missed crashes)[cite: 1].
* **Optimizer:** AdamW with a learning rate of $10^{-3}$ and weight decay of $10^{-4}$[cite: 1].
* **Scheduler:** CosineAnnealingLR smoothly ramping down over 30 epochs to achieve the optimal global minimum[cite: 1].

---

## 📈 Results & Comparative Analysis

The GNN-LSTM was evaluated on a held-out test set of 4,000 temporal windows against standard industry and state-of-the-art baselines[cite: 1]. 

*The model successfully proved that injecting pre-computed spatial correlation topologies into a temporal momentum engine creates a significantly more robust risk predictor than standard deep learning architectures[cite: 1].*

| Model Architecture | Accuracy | Precision (Crash) | Recall (Catch Rate) | F1-Score | Inference Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost (Industry ML Baseline)** | 64.9% | 74.6% | 78.9% | 76.7% | 0.03 ms |
| **1D-CNN (Spatial DL Baseline)** | 72.3% | 73.1% | 98.3% | 83.8% | 0.25 ms |
| **Standard LSTM (Temporal DL Baseline)** | 65.4% | 72.1% | 86.0% | 78.5% | 0.48 ms |
| **DeepLOB (SOTA Hybrid Benchmark)** | 68.5% | 73.1% | 90.1% | 80.7% | 0.51 ms |
| **GNN-LSTM (Proposed Hybrid)** | **73.2%** | **73.2%** | **100.0%** | **84.5%** | **0.59 ms** |

**Note:** The GNN-LSTM achieved a flawless 100% Recall, making it ideal for algorithmic downside protection where missing a crash is catastrophic[cite: 1].

---

## 📁 Repository Structure

```text
├── data_module.py          # FI-2010 LOB extraction, Z-score normalization, and temporal striding
├── models/
│   ├── gnn_lstm.py         # The proposed Dual-Stream Graph/LSTM architecture
│   ├── dl_baselines.py     # 1D-CNN, Standard LSTM, and DeepLOB benchmark models
│   └── ml_baselines.py     # XGBoost baseline implementation
├── train.py                # Training loop, optimizer, scheduler, and asymmetric loss calculation
├── analyze.py              # Evaluation script (Accuracy, Precision, Recall, F1)
└── results/                # Visualizations, comparative matrices, and radar charts

How to Run
Install Dependencies:

Bash
pip install -r requirements.txt
Download Dataset:
Ensure the FI-2010 dataset is placed in the data/ directory.

Train the Model:

Bash
python train.py
Evaluate & Analyze Baselines:

Bash
python analyze.py
