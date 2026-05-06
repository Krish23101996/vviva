# 📘 PART 3: MACHINE LEARNING & AI DEEP DIVE

---

## 3.1 Model Architectures

### EfficientNet-B0 (Primary Model)

**What is EfficientNet?**
- Developed by Google Brain (Tan & Le, 2019)
- Uses **compound scaling** — simultaneously scales network depth, width, and resolution
- EfficientNet-B0 is the base model; B1-B7 are scaled-up versions
- **Key insight:** Scaling only one dimension (e.g., just depth) gives diminishing returns. Compound scaling balances all three.

**Architecture Details:**
| Property | Value |
|----------|-------|
| Total parameters | ~5.3 Million |
| Feature dimension | 1280 |
| Activation function | SiLU (Swish) = x × σ(x) |
| Building block | Mobile Inverted Bottleneck (MBConv) |
| Squeeze-and-Excitation | Yes (channel attention) |
| Input size | 224 × 224 × 3 |
| Pre-trained on | ImageNet-1K (1.2M images, 1000 classes) |

**What is SiLU/Swish?**
```
SiLU(x) = x × sigmoid(x) = x × (1 / (1 + e^(-x)))
```
- Unlike ReLU which hard-clips negatives to 0, SiLU is **smooth and non-monotonic**
- Allows small negative gradients to flow → better for deep networks
- Self-gated: the function gates itself using the sigmoid

**What is MBConv (Mobile Inverted Bottleneck)?**
- Core building block of EfficientNet
- **Inverted** because it expands channels first (unlike traditional bottleneck which compresses)
- Structure: Expand (1×1 conv) → Depthwise conv (3×3) → Squeeze-and-Excite → Project (1×1 conv)
- Depthwise separable convolutions reduce parameter count significantly

### ResNet-18 (Comparison Model)

**What is ResNet?**
- Developed by Microsoft Research (He et al., 2015)
- Introduced **skip connections** (residual connections) that solve the vanishing gradient problem
- ResNet-18 has 18 layers with 4 residual blocks

| Property | Value |
|----------|-------|
| Total parameters | ~11.2 Million |
| Feature dimension | 512 |
| Activation function | ReLU |
| Building block | BasicBlock (2 conv layers + skip connection) |
| Input size | 224 × 224 × 3 |

**Skip Connection Formula:**
```
output = F(x) + x   ← identity shortcut
```
Where F(x) is the residual function (2 conv layers). This allows gradients to flow directly through the skip path.

---

## 3.2 Multimodal Fusion Strategy

### What is Multimodal Learning?
- Using **multiple types/modalities of data** together (here: image + tabular weather data)
- Each modality carries complementary information
- The hypothesis: weather conditions influence which diseases occur

### Fusion Types (Theory)

| Fusion Type | When Fused | Our Method |
|-------------|-----------|------------|
| **Early Fusion** | Before feature extraction (raw data concatenation) | ❌ Not used |
| **Late Fusion** | After feature extraction (feature concatenation) | ✅ **Used** |
| **Attention Fusion** | Learned attention weights between modalities | ❌ Not used |

### Why Late Fusion?
1. **Different data types** — images and numbers need different preprocessing
2. **Different feature spaces** — CNN features are 1280-dim, env features are 3-dim
3. **Simplicity** — concatenation is straightforward and effective
4. **Separate extractors** — each modality has its own specialized network

### The Fusion Formula
```
img_features = CNN(image)                      # [batch, 1280]
env_features = MLP(temperature, humidity, rain) # [batch, 32]
fused = concatenate(img_features, env_features) # [batch, 1312]
output = Classifier(fused)                      # [batch, 5]
```

---

## 3.3 Training Process — The 3-Stage Progressive Strategy

### The Modality Imbalance Problem

> **Problem:** When training a multimodal model end-to-end from scratch, the massive pre-trained CNN (5.3M params) **dominates** the tiny Env MLP (608 params). The CNN's gradients are so strong that the loss function is minimized entirely through image features, and the model **never learns to use weather data**.

### Solution: 3-Stage Progressive Unfreezing

```
STAGE 1: WARM-UP (Classifier Only)
────────────────────────────────────
• CNN:        ❄️ FROZEN
• Env MLP:    ❄️ FROZEN
• Classifier: 🔥 TRAINING (lr=1e-3)
• Epochs: 3
• Env input: zeros (dummy)
• Purpose: Let randomly-initialized classifier learn to map
           CNN features to disease classes without destroying
           pretrained weights

STAGE 2: FORCE MODALITY LEARNING (Env + Classifier)
────────────────────────────────────────────────────
• CNN:        ❄️ FROZEN
• Env MLP:    🔥 TRAINING (lr=3e-3)  ← higher LR, learning from scratch
• Classifier: 🔥 TRAINING (lr=1e-3)
• Epochs: 3
• Env input: REAL weather data from env_data.csv
• Purpose: CNN is frozen, so the ONLY way to reduce loss further
           is by learning useful weather representations.
           This FORCES the Env MLP to learn.

STAGE 3: FULL FINE-TUNING (Everything)
──────────────────────────────────────
• CNN:        🔥 TRAINING (lr=1e-4)  ← very small LR
• Env MLP:    🔥 TRAINING (lr=1e-4)
• Classifier: 🔥 TRAINING (lr=1e-4)
• Epochs: 4
• Purpose: All components fine-tuned together to find
           optimal fusion state. Small LR prevents
           catastrophic forgetting of pretrained features.

TOTAL: 3 + 3 + 4 = 10 epochs
```

### Why Different Learning Rates?
| Component | Learning Rate | Reason |
|-----------|--------------|--------|
| CNN (Stage 3) | 1e-4 | Already has good ImageNet features, tiny adjustments needed |
| Env MLP (Stage 2) | 3e-3 | Randomly initialized, needs to learn from scratch → higher LR |
| Classifier | 1e-3 | Moderate LR for balanced learning |

---

## 3.4 Loss Function: CrossEntropyLoss

### Formula
```
CrossEntropy = -∑ y_i × log(p_i)
```
Where:
- `y_i` = ground truth (one-hot encoded: [1, 0, 0, 0, 0] for Early Blight)
- `p_i` = predicted probability for class i

### Why CrossEntropyLoss?
1. **Standard for multi-class classification** (5 mutually exclusive classes)
2. **Logarithmic penalty** — heavily penalizes confident wrong predictions
3. **PyTorch's CrossEntropyLoss** internally applies LogSoftmax + NLLLoss
4. **No Softmax in model output** — because CrossEntropyLoss already handles it

### Example
If true class is "Early Blight" (index 0) and model predicts:
```
logits = [3.2, 0.5, -0.1, 0.8, -1.2]
softmax → [0.85, 0.06, 0.03, 0.04, 0.02]
loss = -log(0.85) = 0.16  ← low loss (correct, confident)

vs. if model predicts wrongly:
softmax → [0.05, 0.60, 0.15, 0.10, 0.10]
loss = -log(0.05) = 3.00  ← high loss (wrong, confident)
```

---

## 3.5 Optimizer: Adam

### Full Name
**Adam** = **Ada**ptive **M**oment Estimation

### How It Works
Maintains two running averages per parameter:
1. **First moment (m)** — exponential moving average of gradients (like momentum)
2. **Second moment (v)** — exponential moving average of squared gradients (like RMSProp)

### Update Rule
```
m_t = β₁ × m_{t-1} + (1 - β₁) × g_t        # momentum
v_t = β₂ × v_{t-1} + (1 - β₂) × g_t²        # velocity
m̂_t = m_t / (1 - β₁^t)                       # bias correction
v̂_t = v_t / (1 - β₂^t)                       # bias correction
θ_t = θ_{t-1} - α × m̂_t / (√v̂_t + ε)       # parameter update
```

Default hyperparameters: β₁=0.9, β₂=0.999, ε=1e-8

### Why Adam over SGD?
| Feature | SGD | Adam |
|---------|-----|------|
| Learning rate | Same for all params | **Adaptive per-parameter** |
| Convergence | Slower but may generalize better | **Faster convergence** |
| Tuning required | Needs careful LR scheduling | **Less sensitive to LR** |
| Memory | O(params) | O(2 × params) — stores m and v |
| Best for | Very large datasets | **Small-medium datasets** ✅ |

---

## 3.6 Data Augmentation

### Training Augmentations Applied
```python
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),          # Random crop + resize
    transforms.RandomHorizontalFlip(),          # p=0.5 left-right flip
    transforms.RandomRotation(25),              # ±25 degrees rotation
    transforms.ColorJitter(0.4, 0.4, 0.4, 0.3),# brightness/contrast/saturation/hue
    transforms.RandomPerspective(0.3, p=0.5),   # Perspective distortion
    transforms.ToTensor(),
    transforms.Normalize(...)
])
```

### Why Each Augmentation Matters

| Augmentation | What It Simulates | Why Needed |
|-------------|-------------------|------------|
| RandomResizedCrop | Farmer holds phone at different distances | Scale invariance |
| RandomHorizontalFlip | Leaf orientation doesn't matter | Doubles dataset |
| RandomRotation(25°) | Phone held at different angles | Rotation invariance |
| ColorJitter | Different lighting, time of day, phone cameras | Color robustness |
| RandomPerspective | Camera angle variations | Geometric robustness |

### Test Transform (No Augmentation)
```python
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Only resize
    transforms.ToTensor(),          # Convert to tensor
    transforms.Normalize(...)       # Normalize
])
```
**Why no augmentation at test time?** Because we want consistent, reproducible predictions.

---

## 3.7 Evaluation Metrics

### Accuracy
```
Accuracy = Correct Predictions / Total Predictions
```
- Simple but can be misleading with imbalanced classes

### Precision
```
Precision = TP / (TP + FP)
```
- "Of all samples predicted as Disease X, how many actually are Disease X?"
- High precision = few false positives

### Recall (Sensitivity)
```
Recall = TP / (TP + FN)
```
- "Of all actual Disease X samples, how many did we correctly identify?"
- High recall = few false negatives
- **Critical in medical/agricultural settings** — missing a disease is dangerous

### F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
- Harmonic mean of precision and recall
- Balances both metrics into a single score

### Confusion Matrix
- NxN matrix where N = number of classes (5 here)
- Row = true class, Column = predicted class
- Diagonal = correct predictions
- Off-diagonal = misclassifications

---

## 3.8 Grad-CAM (Explainability)

### What is Grad-CAM?
**Gradient-weighted Class Activation Mapping** — a technique to visualize which regions of an input image are most important for the model's prediction.

### How It Works (Step by Step)
```
1. Forward pass: Input image → model → prediction (e.g., "Early Blight")

2. Backward pass: Compute gradients of the predicted class score
   with respect to the feature maps of the LAST convolutional layer

3. Global Average Pooling of gradients:
   weights_k = (1/Z) × ΣΣ ∂y_c/∂A_k(i,j)
   (average gradient for each feature map channel k)

4. Weighted combination of feature maps:
   heatmap = ReLU(Σ weights_k × A_k)
   (ReLU keeps only positive contributions)

5. Resize heatmap to original image size

6. Overlay on original image with color map (JET)
```

### Target Layers
| Model | Target Layer | Why |
|-------|-------------|-----|
| EfficientNet-B0 | `model.features[-1]` | Last block of feature extractor |
| ResNet-18 | `model.layer4[-1]` | Last residual block |

### Multimodal Grad-CAM: Weather Sensitivity Analysis
- Same leaf image is shown under 3 weather scenarios:
  - ☀️ Hot & Dry (38°C, 30% humidity, 2mm rain)
  - 🌦️ Warm & Humid (27°C, 85% humidity, 25mm rain)
  - 🌧️ Cool & Wet (16°C, 95% humidity, 50mm rain)
- Grad-CAM heatmaps are compared using **SSIM** (Structural Similarity Index)
- Low SSIM = weather **shifts** where the model looks → high weather sensitivity
- High SSIM = model focuses on **same region** regardless of weather

---

## 3.9 Overfitting/Underfitting Handling

### Overfitting Prevention Strategies Used

| Strategy | How It Helps |
|----------|-------------|
| **Transfer Learning** | Pre-trained weights provide strong initialization, less overfitting |
| **Data Augmentation** | Increases effective dataset size, adds variety |
| **Progressive Unfreezing** | Freezing CNN prevents destroying pretrained features |
| **Small Learning Rate (Stage 3)** | 1e-4 prevents large weight updates |
| **Lab → Field Testing** | Training on lab images, testing on field images validates generalization |

### What's NOT Used (and Why It Could Improve)
| Missing Strategy | Why It Would Help |
|-----------------|-------------------|
| Dropout | Would reduce co-adaptation of neurons |
| Weight Decay (L2) | Would penalize large weights |
| Early Stopping | Would stop training when validation loss stops improving |
| Learning Rate Scheduling | Cosine annealing would improve convergence |
| Label Smoothing | Would prevent overconfident predictions |

---

## 3.10 Why This Model Over Others?

### Model Comparison

| Model | Parameters | Accuracy (expected) | Speed | Why Chosen/Not |
|-------|-----------|-------------------|-------|---------------|
| **EfficientNet-B0** | 5.3M | Highest | Fast on CPU | ✅ **Best accuracy-to-parameter ratio** |
| ResNet-18 | 11.2M | Good | Fast | Baseline comparison |
| VGG-16 | 138M | Good | Slow | ❌ Too many parameters, slow inference |
| ResNet-50 | 25.6M | Very good | Medium | ❌ Overkill for 5 classes |
| MobileNetV2 | 3.4M | Good | Fastest | ❌ Could be used but EfficientNet beats it |

### Why EfficientNet Multimodal?
1. **Compound scaling** gives better features per parameter
2. **SiLU activation** provides smoother gradient flow than ReLU
3. **Multimodal fusion** uses disease-relevant weather context
4. **Smallest model** (5.3M) with highest accuracy = best for CPU deployment
5. **Progressive training** ensures both modalities contribute

---

## 3.11 Dataset Details

### Structure
```
dataset/
├── lab/
│   ├── train/          ← Training set (lab-sourced PlantVillage images)
│   │   ├── Early_blight/
│   │   ├── Late_blight/
│   │   ├── Leaf_Mold/
│   │   ├── Septoria_leaf_spot/
│   │   └── Yellow_Leaf_Curl_Virus/
│   └── test/           ← Lab test set
└── field/
    └── test/           ← Field test set (real-world images)
        ├── Early_blight/
        ├── Late_blight/
        ├── Leaf_Mold/
        ├── Septoria_leaf_spot/
        └── Yellow_Leaf_Curl_Virus/
```

### Environmental Data (`env_data.csv`)
- **~1550 rows** — one per training image
- **Columns:** path, temperature, humidity, rainfall
- **Source:** Simulated based on disease-weather correlations from agricultural literature
- **Example ranges:**
  - Early Blight: Temp 24-30°C, Humidity 60-80%, Rainfall 2-8mm
  - Late Blight: Temp 15-24°C, Humidity 80-95%, Rainfall 8-20mm
  - Yellow Leaf Curl Virus: Hot/dry conditions

### Lab vs Field Images
| Aspect | Lab Images | Field Images |
|--------|-----------|-------------|
| Source | PlantVillage dataset | Real-world captures |
| Background | Clean, controlled | Noisy, natural |
| Lighting | Consistent | Variable |
| Purpose | Training | Testing generalization |
| Difficulty | Easy for model | Hard for model |

---

## 3.12 Limitations

1. **Only 5 diseases** — many more tomato diseases exist (Bacterial Spot, Mosaic Virus, etc.)
2. **No "Healthy" class** — assumes every leaf has a disease
3. **Single-leaf analysis** — cannot analyze whole plant or multiple leaves
4. **Simulated env data** — environmental data is generated, not measured from real weather stations during image capture
5. **No validation set** — training uses train split only, no held-out validation during training
6. **No dropout/regularization** in the original models (overfitting risk)
7. **CPU-only inference** — no GPU acceleration in deployment
8. **Static weather input** — user enters weather manually (though OpenWeatherMap integration exists)
9. **No class imbalance handling** — assumes balanced class distribution
10. **Limited geographic diversity** — PlantVillage images are primarily from specific regions
