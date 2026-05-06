# 📘 PART 9: EXAMINER MODE — 50 RAPID-FIRE QUESTIONS

> Simulate a real viva. Cover each question in 30-60 seconds.

---

## 🔴 ROUND 1: WARM-UP (10 Questions)

**1. What is your project about?**
→ "FarmGuard AI — a multimodal deep learning web app that detects 5 tomato leaf diseases using leaf images + weather data and provides treatment recommendations."

**2. How many diseases? Name them.**
→ "5 diseases: Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Yellow Leaf Curl Virus."

**3. What deep learning framework did you use?**
→ "PyTorch with TorchVision for pre-trained models."

**4. What is the input to your model?**
→ "A 224×224 RGB image tensor and a 3-value environment tensor (temperature, humidity, rainfall)."

**5. What is the output?**
→ "5 logits (one per disease class), converted to probabilities via softmax. The highest probability is the prediction."

**6. What backend framework?**
→ "FastAPI for production (async, auto-docs), Flask for development."

**7. What is the image resolution you use?**
→ "224 × 224 pixels — the standard ImageNet input resolution."

**8. What is transfer learning?**
→ "Reusing a model pre-trained on ImageNet (1.2M images) and fine-tuning it on our smaller tomato dataset."

**9. What web server do you use?**
→ "Uvicorn — an ASGI server that runs FastAPI applications."

**10. What external API do you use?**
→ "OpenWeatherMap API — fetches real-time temperature, humidity, and rainfall based on the farmer's GPS coordinates."

---

## 🟡 ROUND 2: TECHNICAL DEPTH (15 Questions)

**11. What is EfficientNet?**
→ "A CNN family by Google Brain that uses compound scaling to balance depth, width, and resolution. EfficientNet-B0 has 5.3M parameters."

**12. What activation function does EfficientNet use?**
→ "SiLU (Swish) — x × sigmoid(x). It's smooth and non-monotonic, unlike ReLU which hard-clips negatives."

**13. What is the feature dimension from EfficientNet-B0?**
→ "1280 dimensions. We replace the original classifier head with nn.Identity() to extract raw features."

**14. What is the MLP architecture for environmental data?**
→ "Linear(3→16) → ReLU → Linear(16→32) → ReLU. Total: 608 parameters."

**15. How do you fuse image and weather features?**
→ "Late fusion via concatenation: 1280 (image) + 32 (env) = 1312-dim vector, then passed to a 2-layer classifier."

**16. What is the classifier architecture?**
→ "Linear(1312→128) → ReLU → Linear(128→5). Outputs 5 raw logits."

**17. What loss function do you use?**
→ "CrossEntropyLoss — standard for multi-class classification. It internally applies LogSoftmax + NLLLoss."

**18. What optimizer?**
→ "Adam — adaptive moment estimation. Maintains per-parameter learning rates using first and second moment estimates."

**19. What is the batch size?**
→ "16."

**20. How do you normalize images?**
→ "Using ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225] — because our backbone is pre-trained on ImageNet."

**21. How do you normalize environmental data?**
→ "Min-max scaling: temp (10-40°C), humidity (20-100%), rainfall (0-60mm) → all mapped to [0, 1]."

**22. What data augmentations do you apply?**
→ "RandomResizedCrop, HorizontalFlip, Rotation(±25°), ColorJitter (brightness, contrast, saturation, hue), RandomPerspective."

**23. What is the leaf validation technique?**
→ "Convert to HSV, calculate green pixel ratio (Hue 25-90). If >10% green pixels, it's a leaf."

**24. Why HSV instead of RGB for leaf validation?**
→ "HSV separates color (Hue) from brightness (Value), making green detection robust to different lighting conditions."

**25. What is Grad-CAM?**
→ "Gradient-weighted Class Activation Mapping — computes gradients of the prediction w.r.t. the last conv layer to create a heatmap showing which image regions influenced the prediction."

---

## 🔵 ROUND 3: DEEP TECHNICAL (15 Questions)

**26. Explain the 3-stage progressive training in 30 seconds.**
→ "Stage 1: Train classifier only, CNN and Env frozen. Stage 2: Unfreeze Env MLP, CNN stays frozen — forces environment to learn. Stage 3: Unfreeze everything, fine-tune with small learning rate. Solves the modality imbalance where the CNN dominates."

**27. What is the modality imbalance problem?**
→ "In end-to-end multimodal training, the large pre-trained CNN dominates gradient updates, so the small Env MLP never learns. The model ignores weather data entirely."

**28. Why is Stage 2 the most critical?**
→ "Because the CNN is frozen, the ONLY path to reduce loss is through the Env MLP. The model is physically forced to learn weather representations."

**29. Why different learning rates in Stage 2?**
→ "Env MLP (3e-3) is learning from random initialization — needs higher LR. Classifier (1e-3) is already partially trained from Stage 1 — needs lower LR for refinement."

**30. Why is Stage 3's learning rate so small (1e-4)?**
→ "To prevent catastrophic forgetting of pre-trained ImageNet features. Large updates would destroy the useful visual features the backbone already knows."

**31. What is catastrophic forgetting?**
→ "When fine-tuning a pre-trained model, large weight updates can overwrite the valuable features learned on the original dataset (ImageNet), degrading performance."

**32. Why no Softmax in the model during training?**
→ "CrossEntropyLoss already includes LogSoftmax. Adding Softmax would apply it twice — redundant and numerically unstable."

**33. What is the difference between model.train() and model.eval()?**
→ "train() enables dropout and uses batch-level statistics for batch norm. eval() disables dropout and uses running averages for batch norm. We use eval() for inference."

**34. What is torch.no_grad() and why do you use it during inference?**
→ "It disables gradient computation — saves memory and speeds up inference since we don't need backpropagation during prediction."

**35. What is the difference between SGD and Adam?**
→ "SGD uses the same learning rate for all parameters. Adam adapts learning rates per-parameter using running averages of gradients (momentum) and squared gradients (velocity). Adam converges faster with less tuning."

**36. What is depthwise separable convolution?**
→ "Splits standard convolution into: (1) depthwise — one 3×3 filter per channel (spatial features), (2) pointwise — 1×1 conv combining channels. ~8x fewer parameters than standard conv."

**37. What is Squeeze-and-Excitation?**
→ "Channel attention: Global average pool → 2 FC layers → sigmoid → scale channels by learned importance weights. Used in EfficientNet's MBConv blocks."

**38. How does your model handle a non-leaf image?**
→ "HSV green ratio check. If less than 10% of the image is green (H: 25-90), we reject it with an error message before prediction."

**39. What SSIM metric do you use in Grad-CAM analysis?**
→ "Structural Similarity Index measures how similar two heatmaps are. Low SSIM between different weather conditions proves the model's attention shifts with weather — proving multimodal utility."

**40. What is the difference between your lab and field datasets?**
→ "Lab images from PlantVillage have clean backgrounds and consistent lighting. Field images are real-world with noisy backgrounds, variable lighting, and occlusion. We train on lab and test on field to validate generalization."

---

## ⚫ ROUND 4: SCENARIO & CRITICAL THINKING (10 Questions)

**41. A farmer uploads a photo of a banana leaf. What happens?**
→ "If it has enough green pixels (>10%), the leaf validation passes and the model will predict one of the 5 tomato diseases — likely with low confidence. This is a limitation. Solution: add an 'Other/Unknown' class or confidence threshold."

**42. What if temperature and humidity values are swapped?**
→ "The min-max normalization would clip/stretch the values incorrectly. A temperature of 80 (meant as humidity) would normalize to (80-10)/(40-10) = 2.33, which is out of the [0,1] range. This could shift the Env MLP's output significantly, potentially changing the prediction."

**43. Your model says 'Late Blight' with 99% confidence but the weather is 35°C and dry. Should the farmer trust it?**
→ "This is suspicious because Late Blight thrives in cool, wet conditions. The high confidence could mean the visual symptoms are very clear, but the weather context contradicts it. In a production system, I would add a warning: 'Weather conditions are atypical for this disease — consider a second opinion.'"

**44. How would you add a 6th disease?**
→ "Collect training images for the new disease, add its weather data to env_data.csv, change the classifier output from 5 to 6 (Linear(128→6)), add disease info to the DISEASE_INFO dictionary, and retrain the model. The backbone doesn't need to change."

**45. Can your model work offline without internet?**
→ "The prediction model runs locally and doesn't need internet. The only online dependency is the OpenWeatherMap API for auto-detecting weather. For offline use, the farmer would manually enter weather data."

**46. How would you deploy this to a thousand farmers?**
→ "Containerize with Docker, deploy on cloud (AWS/GCP) with auto-scaling, add NGINX load balancer, use GPU instances for faster inference, add rate limiting and authentication, serve via HTTPS."

**47. What if your training data has more Early Blight images than others?**
→ "Class imbalance would bias the model toward predicting Early Blight. Solutions: (1) weighted CrossEntropyLoss, (2) oversampling minority classes, (3) undersampling majority class, (4) SMOTE for augmentation."

**48. How do you know your Grad-CAM is correct?**
→ "We visually verify it focuses on diseased regions, not background. Quantitatively, we could compute IoU against expert-annotated disease masks. Our weather sensitivity analysis provides additional validation — different heatmaps under different conditions show the model isn't just memorizing patterns."

**49. Why not use a database?**
→ "The app is stateless — each prediction is independent. No user accounts, no history. For a production deployment, we would add PostgreSQL for prediction logging, user management, and analytics."

**50. What is the single most innovative thing about your project?**
→ "The 3-stage progressive training strategy. It's a principled solution to the modality imbalance problem in multimodal learning — Stage 2 physically forces the environment branch to learn by freezing the dominant CNN, ensuring weather data genuinely contributes to predictions."
