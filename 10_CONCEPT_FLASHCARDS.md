# 📘 PART 10: CONCEPT FLASHCARDS

> Read these like flashcards. Cover the answer, try to recall, then check.

---

## CARD 1: EfficientNet vs ResNet

| | EfficientNet-B0 | ResNet-18 |
|--|-----------------|-----------|
| **Parameters** | 5.3M | 11.2M |
| **Feature dim** | 1280 | 512 |
| **Activation** | SiLU (Swish) | ReLU |
| **Key innovation** | Compound scaling | Skip connections |
| **Building block** | MBConv + SE | BasicBlock + residual |
| **Year** | 2019 (Google) | 2015 (Microsoft) |
| **Better for us?** | ✅ Yes (smaller, better accuracy) | ❌ (larger, baseline) |

---

## CARD 2: Training Stages Cheat Sheet

```
Stage 1  →  Only CLASSIFIER trains     →  3 epochs  →  lr=1e-3
Stage 2  →  ENV MLP + CLASSIFIER train  →  3 epochs  →  lr=3e-3 / 1e-3
Stage 3  →  EVERYTHING trains           →  4 epochs  →  lr=1e-4
```
**Memory trick:** "1-2-3" → 1 component, 2 components, 3 (all) components

---

## CARD 3: Activation Functions

| Function | Formula | Used Where | Property |
|----------|---------|-----------|----------|
| **ReLU** | max(0, x) | ResNet, Env MLP, Classifier | Fast, but "dead neurons" |
| **SiLU/Swish** | x × σ(x) | EfficientNet backbone | Smooth, non-monotonic |
| **Sigmoid** | 1/(1+e^(-x)) | Inside SiLU, SE blocks | Output in (0,1) |
| **Softmax** | e^zi / Σe^zj | Inference only | Converts logits to probabilities |

---

## CARD 4: Data Flow Sizes

```
Input Image    → [1, 3, 224, 224]   ← batch=1, RGB, 224×224
After CNN      → [1, 1280]          ← EfficientNet features
Input Env      → [1, 3]             ← temp, humidity, rainfall
After Env MLP  → [1, 32]            ← learned env features
After Concat   → [1, 1312]          ← 1280 + 32
After FC1      → [1, 128]           ← hidden layer
After FC2      → [1, 5]             ← 5 disease logits
After Softmax  → [1, 5]             ← probabilities (sum to 1)
```

---

## CARD 5: Loss & Optimizer

| | CrossEntropyLoss | Adam Optimizer |
|--|-----------------|----------------|
| **Formula** | -Σ y·log(p) | θ = θ - α·m̂/(√v̂+ε) |
| **Purpose** | Measures prediction error | Updates model weights |
| **Internal trick** | Includes LogSoftmax | Per-parameter learning rates |
| **Why chosen** | Multi-class classification | Fast convergence, less tuning |

---

## CARD 6: Preprocessing Pipeline

```
TRAINING:
RandomResizedCrop(224) → HorizontalFlip → Rotation(25°) →
ColorJitter → RandomPerspective → ToTensor → Normalize(ImageNet)

INFERENCE:
Resize(224×224) → ToTensor → Normalize(ImageNet)

ENV DATA:
temp_norm = (temp - 10) / 30
hum_norm  = (hum - 20) / 80
rain_norm = rain / 60
```

---

## CARD 7: Key Design Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Backbone | EfficientNet-B0 (not B7) | Small dataset, CPU deployment |
| Fusion | Concatenation (not attention) | Simple, effective for data size |
| Training | 3-stage progressive (not E2E) | Solves modality imbalance |
| Loss | CrossEntropy (not focal) | Balanced classes, standard |
| Optimizer | Adam (not SGD) | Faster convergence, less tuning |
| LR Stage 3 | 1e-4 (not 1e-3) | Prevents catastrophic forgetting |
| Leaf validation | HSV (not ML-based) | Fast, interpretable, no extra model |
| Frontend | Vanilla JS (not React) | Simple app, no build step needed |
| Server | FastAPI (not Django) | Lightweight, async, auto-docs |

---

## CARD 8: Disease → Weather Mapping

```
Early Blight     → Warm (24-29°C)    + Moderate humidity (60-80%)
Late Blight      → Cool (15-22°C)    + High humidity (>80%)      ← MOST DESTRUCTIVE
Leaf Mold        → Moderate (20-25°C) + Very high humidity (>85%)
Septoria         → Warm (20-25°C)    + Frequent rainfall
YLCV             → Hot + Dry          ← Viral (whitefly-borne)
```

---

## CARD 9: Grad-CAM Steps

```
1. Forward pass → Get prediction
2. Zero all gradients
3. Backward pass → Compute ∂prediction/∂last_conv_features
4. Global Average Pool the gradients → channel weights
5. Weighted sum of feature maps → raw heatmap
6. Apply ReLU (keep positive only)
7. Resize to 224×224
8. Apply colormap (JET) → overlay on original image
```

---

## CARD 10: What to Say vs What NOT to Say

| Situation | ✅ Say | ❌ Don't Say |
|-----------|-------|-------------|
| Don't know answer | "Based on my understanding..." | "I don't know" |
| Weakness found | "That's a valid concern. We address it by..." | "Yeah, it's a problem" |
| Complex question | "Let me break this down..." | "It's complicated" |
| Asked about alternative | "We evaluated X but chose Y because..." | "We didn't try that" |
| Asked about accuracy | "On our field test set..." | "It's about 90% I think" |

---

## CARD 11: File → Purpose Quick Map

```
main.py          → FastAPI server (production, EfficientNet only)
app.py           → Flask server (dev, all 4 models)
efficientnet_multimodal.py → Training: 3-stage progressive
train_resnet18_multimodal.py → Training: ResNet 3-stage
gradcam_multimodal_original.py → Weather sensitivity heatmaps
templates/index.html → Frontend: 3-step wizard
env_data.csv     → Per-image weather data
```

---

## CARD 12: Acronyms to Remember

| Acronym | Full Form |
|---------|-----------|
| CNN | Convolutional Neural Network |
| MLP | Multi-Layer Perceptron |
| SiLU | Sigmoid Linear Unit |
| ReLU | Rectified Linear Unit |
| SE | Squeeze and Excitation |
| MBConv | Mobile inverted Bottleneck Convolution |
| HSV | Hue Saturation Value |
| SSIM | Structural Similarity Index Measure |
| ASGI | Asynchronous Server Gateway Interface |
| CORS | Cross-Origin Resource Sharing |
| API | Application Programming Interface |
| IoU | Intersection over Union |
| TYLCV | Tomato Yellow Leaf Curl Virus |
| NLLLoss | Negative Log-Likelihood Loss |
| GPU | Graphics Processing Unit |
