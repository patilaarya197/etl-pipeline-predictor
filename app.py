import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go

# 1. Redefine the exact architecture so PyTorch can load the weights
class ETLFailurePredictor(nn.Module):
    def __init__(self):
        super(ETLFailurePredictor, self).__init__()
        self.layer1 = nn.Linear(3, 64)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.output_layer = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu1(self.layer1(x))
        x = self.relu2(self.layer2(x))
        x = self.sigmoid(self.output_layer(x))
        return x

# 2. Setup Streamlit Page
st.set_page_config(page_title="ETL Pipeline Monitor", layout="centered")
st.title("🚀 ETL Pipeline Risk Monitor")
st.write("Enter the parameters of a newly submitted job. Our PyTorch model will instantly predict its risk of failure.")

# 3. Recreate the Data Scaler (Crucial so inputs match training data)
@st.cache_data
def get_scaler():
    df = pd.read_csv('data/google_clean_100k.csv')
    X = df[['cpu_request', 'ram_request', 'priority']].values
    scaler = StandardScaler()
    scaler.fit(X)
    return scaler

scaler = get_scaler()

# 4. Load the Trained Model
@st.cache_resource
def load_model():
    model = ETLFailurePredictor()
    model.load_state_dict(torch.load('model.pt', weights_only=True))
    model.eval()
    return model

model = load_model()

# 5. Build the User Interface Inputs
st.markdown("### Job Specifications")
col1, col2 = st.columns(2)

with col1:
    cpu = st.number_input("Requested CPU (e.g., 0.01 to 1.0)", value=0.05, format="%.4f")
    ram = st.number_input("Requested RAM (e.g., 0.01 to 1.0)", value=0.02, format="%.4f")

with col2:
    priority = st.selectbox("Job Priority (0 = Lowest, 11 = Highest)", options=list(range(12)), index=4)

# 6. Make Predictions and Display Gauge Chart
if st.button("Run Risk Analysis", use_container_width=True):
    # Prepare the inputs
    input_data = [[cpu, ram, priority]]
    input_scaled = scaler.transform(input_data)
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    # Pass through the PyTorch model
    with torch.no_grad():
        prediction = model(input_tensor).item()

    st.markdown("---")
    
    # Calculate percentage
    risk_percentage = prediction * 100
    
    # Determine colors and messages
    if prediction > 0.5:
        st.error("🚨 **HIGH RISK OF FAILURE**")
        st.write("*System Recommendation: Review resource constraints before allowing this job into the queue.*")
        bar_color = "darkred"
    else:
        st.success("✅ **SAFE TO RUN**")
        st.write("*System Recommendation: Approved for standard processing.*")
        bar_color = "darkgreen"

    # Draw the Speedometer (Gauge Chart)
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = risk_percentage,
        number = {'suffix': "%", 'font': {'size': 40}},
        title = {'text': "Calculated Risk Probability", 'font': {'size': 24}},
        gauge = {
            'axis': {'range': [0, 100]},
            'bar': {'color': bar_color},
            'steps': [
                {'range': [0, 50], 'color': "lightgreen"},
                {'range': [50, 100], 'color': "lightcoral"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    st.plotly_chart(fig, use_container_width=True)
