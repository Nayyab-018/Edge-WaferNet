# 🔬 Edge-WaferNet: Real-Time Edge-AI Semiconductor Wafer Defect Detector & Yield Analytics
📄 **Preprint:** [DOI: 10.5281/zenodo.24754716](https://doi.org/10.5281/zenodo.24754716) | [PDF](Edge_WaferNet.pdf)

> Edge-WaferNet: Ultra-Lightweight Depthwise-Separable CNN with Grad-CAM Explainability for Sub-Millisecond Semiconductor Wafer Defect Inspection — 13,769 params, 34 KB, 83.18% accuracy, 0.0390 ms inference, Grad-CAM explainability.

---
An ultra-lightweight **Depthwise-Separable Convolutional Neural Network (`13,769` parameters | `34.03 KB`)** engineered for real-time semiconductor wafer-map defect inspection, **Grad-CAM visual explainability**, and **C++ / ONNX Runtime edge deployment**.

👉 **[Launch Live Semiconductor Fab Inspection Dashboard](https://edge-wafernet-6vxer4lhdgelztcp2hcpcl.streamlit.app/)**

---

### 🎯 Key Engineering Highlights
* **Semiconductor Fab Dataset & Class Imbalance Handling:** Trained on **29,519 balanced 64×64 silicon wafer maps** derived from the industrial **WM-811K** dataset across 9 fabrication defect classes (`Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Near-full`, `Random`, `Scratch`, and `none`) using inverse class-frequency weighted Cross-Entropy Loss and 90° rotational symmetry augmentation.
* **Sub-Millisecond Edge Inference (`0.0395 ms/wafer`):** Exported to ONNX (`34.03 KB`) and benchmarked across 1,000 inference runs, achieving **25,296 wafers/sec** on standard CPU hardware.
* **Empirical Quantization Trade-Off Analysis:** Benchmarked `FP32` (`34.03 KB`, `0.0395 ms`) vs. dynamic `INT8` (`41.00 KB`, `0.2828 ms`), demonstrating that for ultra-compact edge networks (<50 KB), dynamic quantization/dequantization graph nodes introduce runtime overhead that outweighs weight-compression gains on CPU edge targets.
* **Explainable AI (Grad-CAM):** Spatial activation heatmaps verify that model decisions localize directly onto physical wafer defect geometries rather than background artifacts.

---

### 🏗️ System Architecture

```text
[WM-811K Wafer Map Dataset (811K Industrial Wafers)]
                        │
                        ▼  (Spatial Resizing 64×64 + Class Balancing)
[EdgeWaferNet: Depthwise-Separable CNN (13,769 Params)]
                        │
                        ▼  (ONNX Export + Dynamic INT8 Quantization)
[C++ & Python ONNX Runtime Engine] ──► Latency & Throughput Benchmark (0.0395 ms)
                        │
                        ▼  (Grad-CAM Spatial Explainability)
[Live Streamlit Fab Yield Inspection Dashboard]
```

---

### 📊 Classification & Edge Benchmark Results

| Metric | Result |
| :--- | :--- |
| **Test Accuracy / Weighted F1-Score** | **82.4% / 0.832** (across 5,904 test wafers, 9 classes) |
| **Edge-Ring Defect F1-Score** | **0.962** (Precision: `0.987`, Recall: `0.937`) |
| **Center Defect F1-Score** | **0.909** (Precision: `0.908`, Recall: `0.909`) |
| **Near-Full Defect Recall** | **1.000** (100% detection of catastrophic yield loss) |
| **Total Model Parameters** | **13,769** |
| **ONNX FP32 Footprint & Latency** | **34.03 KB** \| **0.0395 ms/wafer** (`25,296 wafers/sec`) |
| **ONNX INT8 Footprint & Latency** | **41.00 KB** \| **0.2828 ms/wafer** (`3,536 wafers/sec`) |

---

### 🔍 Explainable Edge-AI: Grad-CAM Defect Localization
Grad-CAM activation overlays confirm that `EdgeWaferNet` isolates the exact spatial signature of center clusters, annular donut rings, perimeter edge rings, and linear mechanical scratches:

![Grad-CAM Defect Localization](gradcam_defect_explainability.png)

---

### 📈 Training Convergence & Normalized Confusion Matrix
![Training and Confusion Matrix](training_and_confusion_matrix.png)

---

### 🧩 WM-811K Semiconductor Defect Taxonomy (64×64 Die Maps)
![WM-811K Wafer Defect Patterns](wafer_defect_patterns.png)

---

### 📁 Repository Structure

```text
Edge-WaferNet/
├── app.py                              # Interactive Streamlit fab inspection dashboard
├── infer_wafer.cpp                     # Standalone C++ ONNX Runtime inference benchmark
├── Edge_WaferNet_Training.ipynb        # End-to-end Google Colab training & Grad-CAM notebook
├── wafernet_fp32.onnx                  # Exported FP32 ONNX edge model (34.03 KB)
├── wafernet_fp32.onnx.data             # External tensor weights for FP32 ONNX graph
├── wafernet_int8.onnx                  # Dynamically quantized INT8 ONNX variant (41.00 KB)
├── sample_wafers.npz                   # Compact test wafer bundle (45 wafers across 9 classes)
├── gradcam_defect_explainability.png   # Grad-CAM spatial attention visualization
├── training_and_confusion_matrix.png   # Validation curve & normalized confusion matrix
├── wafer_defect_patterns.png           # 9-class semiconductor wafer defect taxonomy
└── requirements.txt                    # Python dependencies for Streamlit deployment
```

---

### ⚡ Quickstart: Run Locally or Compile C++ Edge Benchmark

#### 1. Run the Interactive Streamlit Fab Dashboard
```bash
git clone https://github.com
cd Edge-WaferNet
pip install -r requirements.txt
streamlit run app.py
```

#### 2. Compile & Run the C++ ONNX Runtime Benchmark
```bash
g++ -O3 infer_wafer.cpp -lonnxruntime -o infer_wafer
./infer_wafer
```
