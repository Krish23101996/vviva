# 📘 PART 8: PPT OUTLINE — Presentation Structure

---

## Recommended: 15-18 Slides, 10-12 Minutes

---

### SLIDE 1: Title Slide
```
🍅 FarmGuard AI
Tomato Leaf Disease Detection using Multimodal Deep Learning

By: [Your Name]
Roll No: [Your Roll Number]
Guide: [Guide Name]
Department: [CSE/IT/AI]
Academic Year: 2025-26
```

---

### SLIDE 2: Problem Statement
```
THE PROBLEM
• Tomato diseases cause 20-40% annual crop losses globally
• Farmers in rural areas lack access to plant pathologists
• By the time diseases are visually identified → already spread
• Existing AI solutions use ONLY images, ignoring weather context

OUR SOLUTION
• AI-powered web app: photo + weather → instant diagnosis
• 5 diseases detected with treatment recommendations
• Multimodal approach: leaf image + environmental data
```

---

### SLIDE 3: Objectives
```
1. Build a deep learning model for 5 tomato diseases
2. Implement multimodal fusion (image + weather)
3. Compare 4 model variants (EfficientNet vs ResNet, image-only vs multimodal)
4. Deploy as a mobile-friendly web application
5. Provide explainability through Grad-CAM
6. Include severity assessment and treatment plans
```

---

### SLIDE 4: Literature Survey / Existing Work
```
EXISTING APPROACHES:
• PlantVillage CNN-based classifiers (image-only)
• Simple CNN models (VGG, ResNet) for disease detection
• Limited to lab-controlled images

GAPS WE ADDRESS:
✅ Multimodal fusion (image + weather) — NOVEL
✅ Progressive training strategy — NOVEL
✅ Lab-to-field generalization testing
✅ Grad-CAM with weather sensitivity analysis
✅ End-to-end deployable system
```

---

### SLIDE 5: System Architecture
```
[USE THE ARCHITECTURE DIAGRAM FROM outputs_original/farmguard_system_architecture.png]
OR draw the text diagram from 02_ARCHITECTURE_AND_CODE_ANALYSIS.md
```

---

### SLIDE 6: Dataset
```
DATASET STRUCTURE:
• Lab Images: PlantVillage (controlled conditions) → Training
• Field Images: Real-world captures → Testing
• 5 classes: Early Blight, Late Blight, Leaf Mold, Septoria, YLCV
• Environmental data: env_data.csv (~1550 rows)
  — Temperature (°C), Humidity (%), Rainfall (mm)

DATA AUGMENTATION:
RandomResizedCrop | HorizontalFlip | Rotation(25°) 
ColorJitter | RandomPerspective
```

---

### SLIDE 7: Model Architecture — EfficientNet Multimodal
```
           IMAGE (224×224×3)
                │
        ┌───────▼───────┐
        │ EfficientNet-B0 │ ← Pre-trained (ImageNet)
        │ (5.3M params)   │
        └───────┬─────────┘
                │ 1280-dim
                │                ENV DATA (temp, hum, rain)
                │                        │
                │               ┌────────▼────────┐
                │               │ MLP (3→16→32)    │
                │               │ (608 params)     │
                │               └────────┬─────────┘
                │                        │ 32-dim
                │                        │
        ┌───────▼────────────────────────▼───────┐
        │          CONCATENATE (1312-dim)          │
        └─────────────────┬───────────────────────┘
                          │
        ┌─────────────────▼───────────────────────┐
        │ Classifier: FC(1312→128→5)               │
        └─────────────────┬───────────────────────┘
                          │
                    5 Disease Classes
```

---

### SLIDE 8: 3-Stage Progressive Training Strategy
```
┌──────────────────────────────────────────────────────┐
│ STAGE 1: WARM-UP (3 epochs, lr=1e-3)                 │
│ ❄️ CNN Frozen | ❄️ Env Frozen | 🔥 Classifier Training │
│ Purpose: Classifier learns to map CNN features        │
├──────────────────────────────────────────────────────┤
│ STAGE 2: FORCE ENV LEARNING (3 epochs, lr=3e-3/1e-3) │
│ ❄️ CNN Frozen | 🔥 Env Training | 🔥 Classifier Training│
│ Purpose: FORCE Env MLP to learn (only path to reduce  │
│          loss since CNN is frozen)                     │
├──────────────────────────────────────────────────────┤
│ STAGE 3: FULL FINE-TUNE (4 epochs, lr=1e-4)          │
│ 🔥 CNN Training | 🔥 Env Training | 🔥 Classifier Training │
│ Purpose: Joint optimization of all components         │
└──────────────────────────────────────────────────────┘
Total: 10 epochs | Solves: Modality Imbalance Problem
```

---

### SLIDE 9: Model Comparison (4 Variants)
```
| Model               | Params | Feature Dim | Training |
|----------------------|--------|-------------|----------|
| ResNet-18 Img Only   | 11.2M  | 512         | Single-stage |
| ResNet-18 Multimodal | 11.2M  | 544         | 3-stage |
| EfficientNet Img Only| 5.3M   | 1280        | 2-stage |
| EfficientNet Multi ✅ | 5.3M   | 1312        | 3-stage |

WINNER: EfficientNet Multimodal
— Best accuracy, smallest size, uses weather context
```

---

### SLIDE 10: Evaluation Results
```
[INSERT CONFUSION MATRIX IMAGES from gradcam_outputs/confusion_matrices/]
[INSERT CLASS-WISE METRICS from gradcam_outputs/classwise_metrics/]

Metrics: Accuracy, Precision, Recall, F1-Score
Evaluated on: Real-world FIELD test images (not lab)
```

---

### SLIDE 11: Grad-CAM Explainability
```
[INSERT GRAD-CAM IMAGES from gradcam_outputs/gradcam_image_only/]

Left: Original Leaf | Middle: EfficientNet Heatmap | Right: ResNet Heatmap

✅ Model focuses on diseased regions (brown spots, lesions)
✅ NOT focusing on background/stems
✅ Visual proof of learned disease features
```

---

### SLIDE 12: Weather Sensitivity Analysis
```
[INSERT MULTIMODAL GRAD-CAM from gradcam_outputs/gradcam_multimodal/]

Same leaf, 3 weather scenarios:
☀️ Hot & Dry → Different heatmap
🌦️ Warm & Humid → Different focus
🌧️ Cool & Wet → Different attention

SSIM Score quantifies the difference
→ PROVES environmental data influences predictions
```

---

### SLIDE 13: Web Application (Demo Screenshots)
```
[INSERT SCREENSHOTS OF THE APP]
3-Step Wizard:
1. Upload Leaf Photo (drag-and-drop, camera capture)
2. Weather Input (auto-detect via GPS, manual entry)
3. Results (disease, confidence, severity, treatment)

Technologies: FastAPI + HTML/CSS/JS
Features: Mobile-responsive, real-time inference, OpenWeatherMap API
```

---

### SLIDE 14: Key Features
```
✅ Multimodal Deep Learning (image + weather)
✅ 5 Disease Detection with Treatment Plans
✅ 3-Stage Progressive Training Strategy
✅ Grad-CAM Explainability + Weather Sensitivity
✅ HSV-based Leaf Validation (prevents bad inputs)
✅ Real-time Weather via OpenWeatherMap API
✅ Mobile-Friendly Web Interface
✅ Severity Assessment (Low/Medium/High)
✅ Lab-to-Field Generalization Testing
✅ 4 Model Variants Compared
```

---

### SLIDE 15: Limitations
```
1. Only 5 diseases (many more exist)
2. No "Healthy" class
3. Simulated environmental data
4. No validation set during training
5. CPU-only deployment
6. Single-leaf analysis only
7. No offline/mobile app version
```

---

### SLIDE 16: Future Scope
```
1. Expand to 10+ diseases + "Healthy" class
2. Use real IoT sensor weather data
3. Deploy as native Android/iOS app
4. Implement attention-based fusion
5. Add disease history tracking with database
6. Multi-crop support (potato, pepper, chili)
7. Edge deployment (TensorFlow Lite)
8. Farmer advisory chatbot integration
```

---

### SLIDE 17: Conclusion
```
• Successfully built a multimodal deep learning system
  for tomato disease detection
• Combines leaf images with weather data for context-aware predictions
• 3-stage training solves modality imbalance
• Grad-CAM provides visual explainability
• Complete web application deployable for real-world use
• Demonstrates that environmental context improves
  agricultural AI accuracy
```

---

### SLIDE 18: References
```
1. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for CNNs
2. He, K., et al. (2016). Deep Residual Learning for Image Recognition
3. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks
4. Hughes, D. P., & Salathé, M. (2015). PlantVillage Dataset
5. PyTorch Documentation — https://pytorch.org
6. FastAPI Documentation — https://fastapi.tiangolo.com
7. OpenWeatherMap API — https://openweathermap.org
```

---

## PPT DESIGN TIPS

1. **Color scheme:** Green (#16a34a) primary + Dark Green (#15803d) + White backgrounds
2. **Font:** Use Inter or Roboto (modern, clean)
3. **Max 6 bullet points per slide**
4. **Use diagrams/images** — not walls of text
5. **Number your slides** — examiners may reference "slide 8"
6. **Include your confusion matrix and Grad-CAM outputs** — visual evidence
7. **Demo if possible** — nothing beats a live working demo
