import time
import numpy as np
import streamlit as st
import onnxruntime as ort
import matplotlib.pyplot as plt

st.set_page_config(page_title="Edge-WaferNet | Semiconductor Defect AI", layout="wide")

st.title("🔬 Edge-WaferNet: Real-Time Semiconductor Wafer Defect Inspection")
st.markdown(
    "**Depthwise-Separable CNN (13.7K Params) | ONNX Edge Inference | WM-811K Fab Yield Analytics**"
)

@st.cache_resource
def load_assets():
    data = np.load("sample_wafers.npz", allow_pickle=True)
    sess_fp32 = ort.InferenceSession("wafernet_fp32.onnx", providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession("wafernet_int8.onnx", providers=["CPUExecutionProvider"])
    return data["X"], data["y"], data["classes"], sess_fp32, sess_int8

X_samples, y_samples, classes, sess_fp32, sess_int8 = load_assets()

# Sidebar controls
st.sidebar.header("⚙️ Fab Edge Sensor Controls")
precision = st.sidebar.radio("Runtime Precision", ["FP32 (34.03 KB - Ultra-Low Latency)", "INT8 Quantized (41.00 KB)"])
selected_class = st.sidebar.selectbox("Filter Test Wafer by Ground-Truth Defect", classes)

matching_idxs = np.where(classes[y_samples] == selected_class)[0]
sample_choice = st.sidebar.slider("Select Wafer Sample ID", 0, len(matching_idxs) - 1, 0)
wafer_idx = matching_idxs[sample_choice]

wafer = X_samples[wafer_idx:wafer_idx+1].astype(np.float32)
true_label = classes[y_samples[wafer_idx]]

sess = sess_fp32 if "FP32" in precision else sess_int8

# Run live inference & measure latency
t0 = time.perf_counter()
for _ in range(20):
    logits = sess.run(None, {"wafer": wafer})[0][0]
latency_ms = ((time.perf_counter() - t0) / 20) * 1000

probs = np.exp(logits - np.max(logits))
probs = probs / np.sum(probs)
pred_idx = int(np.argmax(probs))
pred_label = classes[pred_idx]
confidence = probs[pred_idx] * 100

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted Defect", pred_label, delta="Match" if pred_label == true_label else "Mismatch")
c2.metric("Confidence", f"{confidence:.1f}%")
c3.metric("Edge Inference Latency", f"{latency_ms:.3f} ms")
c4.metric("Est. Fab Throughput", f"{int(1000/max(latency_ms, 0.001)):,} wafers/s")

col_left, col_right = st.columns([1, 1.3])

with col_left:
    st.subheader("Silicon Wafer Die Map (64×64)")
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.imshow(wafer[0, 0], cmap="viridis")
    ax.set_title(f"Ground Truth: {true_label} | Predicted: {pred_label}", fontsize=10, fontweight="bold")
    ax.axis("off")
    st.pyplot(fig)

with col_right:
    st.subheader("Defect Class Probability Distribution")
    fig2, ax2 = plt.subplots(figsize=(6, 4.2))
    colors = ["#0066cc" if i == pred_idx else "#94a3b8" for i in range(len(classes))]
    ax2.barh(classes, probs * 100, color=colors)
    ax2.set_xlabel("Probability (%)")
    ax2.set_xlim(0, 105)
    ax2.invert_yaxis()
    ax2.grid(axis="x", alpha=0.3)
    st.pyplot(fig2)

st.divider()
st.subheader("📊 Model Architecture, Grad-CAM Explainability & Confusion Matrix")
tab1, tab2, tab3 = st.tabs(["Grad-CAM Defect Focus", "Training & Confusion Matrix", "WM-811K Defect Taxonomy"])
with tab1:
    st.image("gradcam_defect_explainability.png", use_container_width=True)
with tab2:
    st.image("training_and_confusion_matrix.png", use_container_width=True)
with tab3:
    st.image("wafer_defect_patterns.png", use_container_width=True)
