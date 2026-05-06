# 📘 PART 1: PROJECT UNDERSTANDING — FarmGuard AI

---

## 1.1 Project Title
**FarmGuard AI — Tomato Leaf Disease Detection using Multimodal Deep Learning**

---

## 1.2 Explain the Project in Simple Words

> **Simple Explanation:**
> FarmGuard AI is a mobile-friendly web application that helps farmers detect diseases in their tomato plants. A farmer takes a photo of a tomato leaf, enters the current weather conditions (temperature, humidity, rainfall), and the app uses Artificial Intelligence to instantly tell them:
> - What disease the leaf has
> - How severe it is
> - What treatment to apply
>
> **Why is it special?**
> Unlike traditional image-only disease detection systems, FarmGuard AI uses **two types of data together** (leaf image + weather data) — this is called **multimodal learning**. Many tomato diseases are directly caused or accelerated by specific weather conditions, so combining both data types makes the diagnosis more accurate.

> **Technical Explanation:**
> FarmGuard AI implements a multimodal deep learning pipeline that fuses visual features extracted from leaf images via a pre-trained EfficientNet-B0 convolutional neural network with environmental tabular data (temperature, humidity, rainfall) processed through a Multi-Layer Perceptron (MLP). The system uses late fusion via feature concatenation and a 3-stage progressive training strategy to prevent modality imbalance. It is deployed as a FastAPI/Flask web application with real-time inference on CPU.

---

## 1.3 Problem Statement

### The Problem
- Tomato is one of the most widely cultivated crops worldwide
- Tomato diseases cause **annual crop losses of 20-40%** globally
- Traditional disease identification requires **trained agricultural experts** who are not always available, especially in rural areas
- By the time farmers visually identify a disease, it may have already spread significantly
- Existing AI solutions use **only images** and ignore critical **environmental context** that influences disease occurrence

### What We Solve
- **Automated, instant disease detection** accessible to any farmer with a smartphone
- **Multimodal analysis** that combines leaf images + weather data for higher diagnostic accuracy
- **Actionable treatment recommendations** that tell farmers exactly what to do
- **Severity assessment** to help farmers prioritize their response

---

## 1.4 Why This Project is Important

| Reason | Detail |
|--------|--------|
| **Food Security** | Tomato is a major food crop. Diseases like Late Blight can destroy an entire field in days |
| **Economic Impact** | Crop losses directly impact farmer income. Early detection saves money |
| **Accessibility** | Farmers in rural areas lack access to agricultural experts. An AI app on their phone bridges this gap |
| **Timeliness** | The app gives instant results vs. waiting days for expert consultation |
| **Environmental Context** | Most diseases are weather-dependent. Our multimodal approach reflects this biological reality |
| **Actionable Output** | Not just "what disease" — but "what to do about it" with specific treatment plans |

---

## 1.5 Real-World Use Case

### Scenario: Farmer Raju in Rural Maharashtra

1. **Morning Inspection:** Raju notices brown spots on his tomato leaves
2. **Opens FarmGuard AI** on his Android phone
3. **Step 1 — Capture:** Takes a photo of the affected leaf
4. **Step 2 — Weather:** The app detects it's 27°C, 85% humidity, moderate rainfall
5. **Step 3 — Results:** The AI says:
   - 🟤 **Early Blight** (Confidence: 92.3%)
   - Severity: **High**
   - Caused by *Alternaria solani* — thrives in warm, humid weather
   - Treatment: Apply Mancozeb fungicide, remove infected leaves, use drip irrigation
6. **Raju acts immediately**, saves his crop from spreading further

### Other Use Cases
- **Agricultural extension officers** using the app for field surveys
- **Greenhouse operators** monitoring disease under controlled conditions
- **Agricultural research** — studying disease-weather correlations
- **Educational tool** for agricultural science students

---

## 1.6 Objectives and Scope

### Objectives
1. Develop a deep learning model that classifies **5 tomato leaf diseases** from images
2. Implement **multimodal fusion** to incorporate environmental weather data alongside images
3. Compare **4 model variants**: ResNet18 Image-Only, ResNet18 Multimodal, EfficientNet Image-Only, EfficientNet Multimodal
4. Deploy the best model as a **real-time web application** with a farmer-friendly mobile UI
5. Provide **severity assessment** and **treatment recommendations** for each disease
6. Implement **explainability** through Grad-CAM visualizations
7. Validate the system on **real-world field images** (not just lab images)

### Scope
| In Scope | Out of Scope |
|----------|-------------|
| 5 tomato diseases | Other crops (potato, pepper, etc.) |
| EfficientNet-B0 & ResNet-18 architectures | Larger models (ResNet-50, EfficientNet-B7) |
| Temperature, humidity, rainfall as env inputs | Soil pH, nutrient data, GPS coordinates |
| Web-based deployment (CPU inference) | Mobile app (native Android/iOS) |
| Single-leaf classification | Multi-leaf or whole-plant analysis |
| Grad-CAM explainability | Other XAI methods (SHAP, LIME) |

### 5 Diseases Detected

| # | Disease | Pathogen | Type | Key Weather Condition |
|---|---------|----------|------|----------------------|
| 1 | **Early Blight** | *Alternaria solani* | Fungal | Warm (24-29°C), alternating wet/dry |
| 2 | **Late Blight** | *Phytophthora infestans* | Oomycete | Cool (15-22°C), high humidity (>80%) |
| 3 | **Leaf Mold** | *Passalora fulva* | Fungal | High humidity (>85%), moderate temp (20-25°C) |
| 4 | **Septoria Leaf Spot** | *Septoria lycopersici* | Fungal | Warm/wet (20-25°C), frequent rain |
| 5 | **Yellow Leaf Curl Virus** | TYLCV (via whiteflies) | Viral | Hot, dry weather (whitefly seasons) |

---

## 1.7 End-to-End Workflow

```
┌─────────────────────────────────────────────────────────────┐
│                    USER (FARMER)                             │
│  📱 Takes photo of leaf + enters weather data               │
└───────────────────────┬─────────────────────────────────────┘
                        │ HTTP POST /predict
                        ▼
┌─────────────────────────────────────────────────────────────┐
│              BACKEND (FastAPI/Flask Server)                   │
│                                                               │
│  1. RECEIVE image file + form data (temp, humidity, rainfall) │
│                                                               │
│  2. VALIDATE image is a leaf                                  │
│     └─ OpenCV HSV analysis → green pixel ratio > 10%          │
│     └─ If NOT a leaf → reject with error message              │
│                                                               │
│  3. PREPROCESS image                                          │
│     └─ Resize to 224×224                                      │
│     └─ Convert to tensor                                      │
│     └─ Normalize with ImageNet mean/std                       │
│                                                               │
│  4. PREPROCESS environmental data                             │
│     └─ Min-Max normalize temp (10-40), hum (20-100), rain(0-60)│
│     └─ Convert rainfall string → numeric (low=5, mod=25, hi=50)│
│     └─ Create [3]-dimensional tensor                          │
│                                                               │
│  5. RUN INFERENCE                                             │
│     └─ Feed image tensor + env tensor to EfficientNet Model   │
│     └─ CNN extracts 1280-dim image features                   │
│     └─ Env MLP extracts 32-dim weather features               │
│     └─ Concatenate → 1312-dim fused vector                    │
│     └─ Classifier: 1312 → 128 → 5 (disease classes)          │
│     └─ Softmax → class probabilities                          │
│     └─ argmax → predicted disease                             │
│                                                               │
│  6. POST-PROCESS                                              │
│     └─ Map prediction to disease name                         │
│     └─ Calculate severity from confidence thresholds          │
│     └─ Look up treatment plan from DISEASE_INFO knowledge base│
│                                                               │
│  7. RETURN JSON response                                      │
└───────────────────────┬─────────────────────────────────────┘
                        │ JSON response
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                    FRONTEND (HTML/CSS/JS)                     │
│                                                               │
│  Display:                                                     │
│  ✅ Disease name + emoji                                      │
│  ✅ Confidence percentage with animated bar                   │
│  ✅ Severity rating (Low / Medium / High)                     │
│  ✅ Disease description                                       │
│  ✅ Cause                                                     │
│  ✅ Step-by-step treatment plan                               │
└─────────────────────────────────────────────────────────────┘
```

### Training Workflow (Offline, One-Time)

```
1. COLLECT DATASET
   ├─ Lab images (PlantVillage dataset — controlled conditions)
   └─ Field images (real-world, noisy conditions)

2. GENERATE ENVIRONMENTAL DATA
   └─ env_data.csv with per-image temperature, humidity, rainfall

3. AUGMENT TRAINING DATA
   └─ RandomResizedCrop, HorizontalFlip, Rotation, ColorJitter, Perspective

4. TRAIN 4 MODEL VARIANTS
   ├─ ResNet-18 Image-Only (10 epochs, single-stage)
   ├─ ResNet-18 Multimodal (10 epochs, 3-stage progressive)
   ├─ EfficientNet-B0 Image-Only (20 epochs, 2-stage)
   └─ EfficientNet-B0 Multimodal (10 epochs, 3-stage progressive)

5. EVALUATE ON FIELD TEST SET
   └─ Confusion matrices, accuracy, per-class metrics

6. GENERATE GRAD-CAM VISUALIZATIONS
   └─ Image-only heatmaps + Multimodal weather sensitivity analysis

7. SELECT BEST MODEL → EfficientNet Multimodal
   └─ Deploy via FastAPI web server
```
