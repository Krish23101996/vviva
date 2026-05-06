# 📘 PART 2: ARCHITECTURE & CODE ANALYSIS

---

## 2.1 System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FRONTEND (Browser)                            │
│   templates/index.html — HTML5 + CSS3 + Vanilla JavaScript           │
│   ┌───────────────────────────────────────────────────────────────┐  │
│   │  3-Step Wizard UI (Mobile-First Design)                       │  │
│   │  Step 1: Upload Leaf Image (drag-drop / file picker)          │  │
│   │  Step 2: Enter Weather Data (temp, humidity, rainfall)        │  │
│   │  Step 3: View Results (disease, severity, treatment)          │  │
│   └───────────────────────────┬───────────────────────────────────┘  │
└───────────────────────────────┼──────────────────────────────────────┘
                                │ POST /predict (multipart/form-data)
                                │ GET /weather?lat=X&lon=Y
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                BACKEND (Python Server)                                │
│                                                                       │
│  ┌─ app.py (Flask) ─────── OR ─────── main.py (FastAPI) ──────────┐ │
│  │                                                                  │ │
│  │  ┌──────────────┐  ┌──────────────┐  ┌───────────────────────┐  │ │
│  │  │ Leaf Validator│  │ Image        │  │ Env Data              │  │ │
│  │  │ (OpenCV/HSV)  │  │ Preprocessor │  │ Normalizer            │  │ │
│  │  │ green_ratio   │  │ Resize 224   │  │ min-max [0,1]         │  │ │
│  │  │ > 10%?        │  │ ToTensor     │  │ rainfall→numeric      │  │ │
│  │  │               │  │ Normalize    │  │                       │  │ │
│  │  └──────┬────────┘  └──────┬───────┘  └──────────┬────────────┘  │ │
│  │         │                  │                      │               │ │
│  │         ▼                  ▼                      ▼               │ │
│  │  ┌─────────────────────────────────────────────────────────────┐  │ │
│  │  │           MultimodalEfficientNet (PyTorch nn.Module)        │  │ │
│  │  │  ┌────────────────────┐   ┌──────────────────────────────┐ │  │ │
│  │  │  │ CNN Backbone        │   │ Environment MLP              │ │  │ │
│  │  │  │ EfficientNet-B0     │   │ Linear(3→16) + ReLU         │ │  │ │
│  │  │  │ (ImageNet pretrained)│  │ Linear(16→32) + ReLU        │ │  │ │
│  │  │  │ Output: 1280-dim    │   │ Output: 32-dim              │ │  │ │
│  │  │  └────────┬───────────┘   └──────────┬───────────────────┘ │  │ │
│  │  │           └─────── CONCATENATE ───────┘                     │  │ │
│  │  │                   │ 1280 + 32 = 1312                        │  │ │
│  │  │           ┌───────▼────────────────┐                        │  │ │
│  │  │           │ Fusion Classifier       │                        │  │ │
│  │  │           │ Linear(1312→128) + ReLU │                        │  │ │
│  │  │           │ Linear(128→5) → logits  │                        │  │ │
│  │  │           └───────┬────────────────┘                        │  │ │
│  │  │                   │                                          │  │ │
│  │  │           Softmax → Probabilities → argmax → Disease        │  │ │
│  │  └─────────────────────────────────────────────────────────────┘  │ │
│  │                                                                   │ │
│  │  Post-Processing:                                                 │ │
│  │  ├── Severity = f(confidence, disease_thresholds)                 │ │
│  │  ├── Treatment = DISEASE_INFO[predicted_disease]["treatment"]     │ │
│  │  └── Return JSON {prediction, confidence, severity, treatment}    │ │
│  └───────────────────────────────────────────────────────────────────┘ │
│                                                                       │
│  External API: OpenWeatherMap → GET /weather (lat/lon → temp/hum/rain)│
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2.2 Module-by-Module Breakdown

### A. Frontend Module (`templates/index.html`)

| Feature | Implementation |
|---------|---------------|
| **Framework** | Vanilla HTML5 + CSS3 + JavaScript (no React/Vue needed) |
| **Design System** | CSS custom properties (variables) for colors, spacing, shadows |
| **Typography** | Inter font from Google Fonts |
| **Layout** | Mobile-first, max-width 520px, glassmorphism cards |
| **UX Pattern** | 3-step wizard with progress dots |
| **File Upload** | HTML5 File API with drag-and-drop support |
| **Image Preview** | FileReader API renders preview before upload |
| **Validation** | Client-side: file type (image/*) and size (10MB max) |
| **Rainfall UI** | Custom radio-button cards (Low/Moderate/High) |
| **API Call** | `fetch('/predict', {method:'POST', body: FormData})` |
| **Results Display** | Dynamic HTML injection with animated confidence bar |
| **Error Handling** | Shows user-friendly error messages from server |
| **Animations** | CSS keyframes: float (logo), fadeSlideIn (steps), spin (loader) |

**Key CSS Design Tokens:**
```css
--primary: #16a34a;        /* Green — agriculture theme */
--radius: 20px;             /* Rounded modern cards */
--shadow: 0 4px 24px rgba(0,0,0,0.06);  /* Subtle depth */
--transition: 0.3s cubic-bezier(0.4, 0, 0.2, 1);  /* Smooth motion */
```

---

### B. Backend Module (Two versions)

#### `app.py` — Flask Version
| Aspect | Detail |
|--------|--------|
| **Framework** | Flask + Flask-CORS |
| **Routes** | `GET /` (index), `POST /predict`, `GET /weather` |
| **Models Loaded** | All 4 models (ResNet img, ResNet multi, EfficientNet img, EfficientNet multi) |
| **Default Model** | EfficientNet Multimodal (best accuracy) |
| **File Handling** | `uuid.uuid4().hex` for unique filenames, prevents collision |

#### `main.py` — FastAPI Version (Production)
| Aspect | Detail |
|--------|--------|
| **Framework** | FastAPI + Uvicorn (ASGI) |
| **Routes** | `GET /` (health check), `POST /predict`, `GET /weather` |
| **Model Loaded** | Only EfficientNet Multimodal (production-optimized) |
| **File Validation** | Checks `content_type` for image/jpeg, image/png |
| **Async** | `async def` endpoints for non-blocking I/O |
| **Error Handling** | `HTTPException` with proper status codes |

---

### C. Model Module — Detailed Architecture

#### MultimodalEfficientNet (Primary Model)

```python
class MultimodalEfficientNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Branch 1: Image Feature Extractor
        self.cnn = models.efficientnet_b0(weights=None)  # ~5.3M parameters
        self.cnn.classifier[1] = nn.Identity()  # Remove original classifier
        # Now outputs 1280-dimensional feature vector

        # Branch 2: Environmental Feature Extractor
        self.env_net = nn.Sequential(
            nn.Linear(3, 16),   # 3 inputs → 16 neurons (3×16 + 16 = 64 params)
            nn.ReLU(),           # Activation
            nn.Linear(16, 32),  # 16 → 32 neurons (16×32 + 32 = 544 params)
            nn.ReLU()            # Activation
        )
        # Total env_net params: 64 + 544 = 608

        # Fusion Classifier
        self.classifier = nn.Sequential(
            nn.Linear(1280 + 32, 128),  # 1312 → 128 (1312×128 + 128 = 167,936 params)
            nn.ReLU(),
            nn.Linear(128, 5)           # 128 → 5 classes (128×5 + 5 = 645 params)
        )

    def forward(self, img, env):
        img_feat = self.cnn(img)           # [B, 1280]
        env_feat = self.env_net(env)       # [B, 32]
        fused = torch.cat([img_feat, env_feat], dim=1)  # [B, 1312]
        return self.classifier(fused)      # [B, 5] — raw logits
```

**Parameter Count Summary:**
| Component | Parameters |
|-----------|-----------|
| EfficientNet-B0 backbone | ~5.3 Million |
| Env MLP | 608 |
| Fusion Classifier | ~168,581 |
| **Total** | **~5.5 Million** |

#### MultimodalResNet (Comparison Model)
- Same architecture pattern but uses ResNet-18 (512-dim features, ~11.2M total params)
- Fusion: 512 + 32 = 544 → 128 → 5

---

### D. Leaf Validation Module

```python
def is_leaf_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)  # Convert BGR to HSV color space
    lower_green = np.array([25, 40, 40])   # Lower bound for green hue
    upper_green = np.array([90, 255, 255]) # Upper bound for green hue
    mask = cv2.inRange(hsv, lower_green, upper_green)  # Binary mask of green pixels
    green_ratio = np.sum(mask > 0) / (224 * 224)  # Fraction of image that is green
    return green_ratio > 0.10  # At least 10% must be green
```

**Why HSV and not RGB?**
- HSV (Hue, Saturation, Value) separates **color** from **brightness**
- In RGB, "green" values change dramatically with lighting
- In HSV, green hue stays within H=25-90 regardless of lighting conditions
- This makes the leaf validation **robust to different lighting**

---

### E. Preprocessing Pipeline

#### Image Preprocessing
```python
transform = transforms.Compose([
    transforms.Resize((224, 224)),              # 1. Resize to model input size
    transforms.ToTensor(),                       # 2. Convert PIL → tensor [0,1]
    transforms.Normalize(                        # 3. ImageNet normalization
        [0.485, 0.456, 0.406],  # mean (R, G, B)
        [0.229, 0.224, 0.225]   # std  (R, G, B)
    )
])
```

**Why ImageNet normalization?**
- The backbone (EfficientNet/ResNet) was pre-trained on ImageNet
- ImageNet images have these specific mean/std statistics
- Using the **same** normalization ensures the input distribution matches what the network expects
- Without this, the pre-trained features would be meaningless

#### Environmental Data Normalization
```python
# Min-Max Scaling to [0, 1]
TEMP_MIN, TEMP_MAX = 10, 40    # °C
HUM_MIN, HUM_MAX = 20, 100    # %
RAIN_MIN, RAIN_MAX = 0, 60    # mm

temp_normalized = (temp - 10) / (40 - 10)  # e.g., 25°C → 0.5
hum_normalized  = (hum - 20) / (100 - 20)  # e.g., 70% → 0.625
rain_normalized = (rain - 0) / (60 - 0)    # e.g., 5mm → 0.083
```

**Why min-max and not standardization?**
- Environmental data has **known physical bounds** (temp can't be <10°C or >40°C in tomato farming)
- Min-max maps to a fixed [0, 1] range — same scale as image tensor values
- Neural networks converge faster when all inputs are on similar scales

---

### F. Data Flow Diagram: Input → Output

```
USER INPUT                    PROCESSING                      OUTPUT
─────────                    ──────────                      ──────
                              ┌──────────────┐
leaf_image.jpg ───────────►   │ cv2.imread   │──► green_ratio > 10%? ──► REJECT
                              │ HSV analysis │                           if non-leaf
                              └──────┬───────┘
                                     │ valid leaf
                              ┌──────▼───────┐
                              │ PIL.Image    │
                              │ .open()      │
                              │ .convert(RGB)│
                              └──────┬───────┘
                              ┌──────▼───────┐
                              │ torchvision  │
                              │ transforms   │──► img_tensor [1, 3, 224, 224]
                              │ Resize/Norm  │
                              └──────┬───────┘
                                     │
temperature=25 ──►                   │
humidity=70    ──► normalize_env() ──┤──► env_tensor [1, 3]
rainfall="low" ──► map to 5mm ──────┘
                                     │
                              ┌──────▼───────┐
                              │ CNN backbone │──► img_feat [1, 1280]
                              │(EfficientNet)│
                              └──────┬───────┘
                              ┌──────▼───────┐
                              │ Env MLP      │──► env_feat [1, 32]
                              └──────┬───────┘
                              ┌──────▼───────┐
                              │ torch.cat    │──► fused [1, 1312]
                              └──────┬───────┘
                              ┌──────▼───────┐
                              │ Classifier   │──► logits [1, 5]
                              │ FC layers    │
                              └──────┬───────┘
                              ┌──────▼───────┐
                              │ softmax      │──► probs [0.92, 0.03, 0.02, 0.02, 0.01]
                              │ argmax       │──► pred_class = 0 → "Early Blight"
                              └──────┬───────┘
                              ┌──────▼───────┐
                              │ get_severity │──► "High" (conf > 0.75)
                              │ DISEASE_INFO │──► treatment list, description
                              └──────┬───────┘
                                     │
                              JSON RESPONSE:
                              {
                                "prediction": "Early Blight",
                                "confidence": 0.9234,
                                "severity": "High",
                                "treatment": ["Remove infected leaves...", ...]
                              }
```

---

## 2.3 Key Libraries and Why Each is Used

| Library | Purpose | Why This Library? |
|---------|---------|-------------------|
| **PyTorch** | Deep learning framework | Dynamic computation graphs, Pythonic API, strong community |
| **torchvision** | Pre-trained models + image transforms | Provides EfficientNet-B0, ResNet-18, ImageNet weights |
| **FastAPI** | Web framework (production) | Async, automatic OpenAPI docs, type validation |
| **Flask** | Web framework (development) | Simple, lightweight, rapid prototyping |
| **OpenCV (cv2)** | Computer vision operations | HSV conversion, image reading for leaf validation |
| **Pillow (PIL)** | Image loading | Loads images for PyTorch transforms pipeline |
| **NumPy** | Numerical computing | Array operations for green ratio calculation |
| **Pandas** | Data manipulation | Reads and processes env_data.csv |
| **scikit-learn** | ML metrics | Confusion matrices, classification reports |
| **matplotlib** | Plotting | Confusion matrix visualizations, Grad-CAM plots |
| **Uvicorn** | ASGI server | Runs FastAPI in production with async support |
| **requests** | HTTP client | Calls OpenWeatherMap API for weather data |
| **flask-cors** | CORS middleware | Allows cross-origin API calls from frontend |
| **uuid** | Unique IDs | Generates collision-free filenames for uploads |

---

## 2.4 File-by-File Analysis

| File | Lines | Purpose | Key Functions |
|------|-------|---------|--------------|
| `main.py` | 365 | **Production FastAPI server** | `predict()`, `get_weather()`, `is_leaf_image()` |
| `app.py` | 487 | **Flask server (all 4 models)** | Same + loads ResNet models too |
| `efficientnet_multimodal.py` | 227 | **Training: EfficientNet multimodal** | 3-stage progressive training loop |
| `efficientnet_image_only.py` | 130 | **Training: EfficientNet image-only** | 2-stage training (classifier → full) |
| `train_resnet18_multimodal.py` | 231 | **Training: ResNet multimodal** | 3-stage progressive training loop |
| `train_resnet18_image_only.py` | 75 | **Training: ResNet image-only** | Single-stage end-to-end training |
| `test_resnet18.py` | 194 | **Evaluation: ResNet models** | Confusion matrix, accuracy on field test set |
| `evaluate_efficientnet_field.py` | 185 | **Evaluation: EfficientNet models** | Same evaluation for EfficientNet variants |
| `confu.py` | 145 | **Side-by-side confusion matrices** | ResNet vs EfficientNet comparison plot |
| `gradcam_image_only_original.py` | 211 | **Grad-CAM for image-only models** | Heatmap overlays for EfficientNet & ResNet |
| `gradcam_multimodal_original.py` | 282 | **Grad-CAM for multimodal models** | Weather sensitivity analysis with SSIM |
| `gradcam_compare_resnet_vs_efficientnet.py` | 153 | **Grad-CAM side-by-side** | Interactive comparison tool |
| `templates/index.html` | 1171 | **Frontend UI** | 3-step wizard, upload, results display |
| `env_data.csv` | 1550+ | **Environmental data** | Per-image temp, humidity, rainfall values |
| `requirements.txt` | 10 | **Dependencies** | All Python packages needed |
