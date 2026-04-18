# 🚀 ETL Pipeline Risk Predictor (PyTorch)

An end-to-end Deep Learning application built to proactively predict cluster job failures and ETL bottlenecks before they execute in a production environment.

This project processes real-world server logs from the **Google Cluster Data** trace. It utilizes a custom PyTorch neural network to classify the probability of job eviction/failure based on requested CPU, requested RAM, and job priority. The model is served via an interactive Streamlit monitoring dashboard.

## 🛠️ Technology Stack
* **Data Engineering:** Pandas, Scikit-Learn (Data cleaning, feature scaling, tensor conversion)
* **Deep Learning:** PyTorch (`nn.Module`, Adam Optimizer, BCELoss)
* **Frontend UI:** Streamlit, Plotly (Interactive risk gauge)

## 📂 Project Architecture
The pipeline is fully modular:
1.  **Data Extraction:** Ingests and cleans 100,000 rows from the raw Google Cluster trace.
2.  **Tensor Preparation:** Handles feature scaling (`StandardScaler`) and converts DataFrames into PyTorch-ready Tensors.
3.  **Model Training:** Defines the DNN architecture, executes the training loop, evaluates metrics (Accuracy, F1, ROC-AUC), and saves the trained weights (`model.pt`).
4.  **Live Dashboard (`app.py`):** A Streamlit application that loads the trained weights and serves risk predictions for newly inputted job metrics.

## 🚀 How to Run Locally

**1. Install Dependencies**
```bash
pip install torch pandas scikit-learn streamlit plotly seaborn matplotlib