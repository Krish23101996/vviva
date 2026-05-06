# 📘 PART 4: BACKEND, API & DATABASE ANALYSIS

---

## 4.1 API Routes

### FastAPI Version (`main.py` — Production)

| Method | Route | Purpose | Input | Output |
|--------|-------|---------|-------|--------|
| `GET` | `/` | Health check | None | `{"status": "ok", "message": "FarmGuard AI API is running"}` |
| `POST` | `/predict` | Disease prediction | `multipart/form-data` (image + env data) | JSON with prediction, confidence, severity, treatment |
| `GET` | `/weather` | Fetch real-time weather | Query params: `lat`, `lon` | JSON with temp, humidity, rainfall, city |

### Flask Version (`app.py` — Development)

| Method | Route | Purpose | Notes |
|--------|-------|---------|-------|
| `GET` | `/` | Serve index.html | Uses `render_template()` |
| `POST` | `/predict` | Disease prediction | Same logic, loads all 4 models |
| `GET` | `/weather` | Fetch weather | Same OpenWeatherMap integration |

---

## 4.2 Request-Response Flow

### POST /predict — Detailed Flow

```
CLIENT                              SERVER
──────                              ──────
FormData:
├── file: leaf_image.jpg    ──────► 1. Extract file from request
├── temperature: 25                 2. Validate file exists
├── humidity: 70                    3. Save with unique name (uuid4)
└── rainfall: "low"                 4. Validate it's a leaf (HSV green ratio)
                                    5. If NOT leaf → 400 error
                                    6. Read temp, humidity, rainfall from form
                                    7. Convert rainfall: "low"→5, "moderate"→25, "high"→50
                                    8. Preprocess image: Resize→Tensor→Normalize
                                    9. Normalize env: min-max scaling
                                    10. Run model inference (no_grad)
                                    11. Softmax → probabilities
                                    12. argmax → predicted class
                                    13. Look up disease info
                                    14. Calculate severity
                            ◄────── 15. Return JSON response

Response JSON:
{
    "prediction": "Early Blight",    // or "disease" in Flask version
    "confidence": 0.9234,
    "confidence_pct": 92.3,
    "severity": "High",
    "emoji": "🟤",
    "description": "A common fungal disease...",
    "cause": "Warm, humid weather...",
    "treatment": ["Remove infected leaves...", ...],
    "model_used": "EfficientNet Multimodal"
}
```

### Error Responses

| Status Code | Condition | Response |
|------------|-----------|----------|
| 400 | No image uploaded | `{"error": "No image uploaded"}` |
| 400 | Not a leaf image | `{"error": "This doesn't look like a tomato leaf..."}` |
| 400 | Invalid file type | `{"detail": "Only JPG/PNG images are supported."}` |
| 500 | Server error | `{"error": "Prediction failed: <details>"}` |
| 502 | Weather API error | `{"error": "Weather API error"}` |
| 503 | Weather service down | `{"error": "Cannot reach weather service"}` |
| 504 | Weather timeout | `{"error": "Weather service timed out"}` |

---

## 4.3 GET /weather — OpenWeatherMap Integration

### Flow
```
Frontend: navigator.geolocation.getCurrentPosition()
    │
    ├── Gets lat/lon from browser GPS
    │
    ▼
GET /weather?lat=19.0760&lon=72.8777
    │
    ▼
Server calls: https://api.openweathermap.org/data/2.5/weather
              ?lat=19.0760&lon=72.8777
              &appid=<API_KEY>
              &units=metric
    │
    ▼
Extracts and returns:
{
    "temperature": 28.5,
    "humidity": 75.0,
    "rainfall": 2.5,
    "city": "Mumbai",
    "country": "IN",
    "weather_desc": "Partly Cloudy",
    "wind_speed": 3.2,
    "feels_like": 31.2
}
```

### Error Handling
```python
try:
    resp = http_requests.get(url, timeout=10)
except requests.exceptions.Timeout:      # → 504
except requests.exceptions.ConnectionError:  # → 503
except Exception as e:                    # → 500
```

---

## 4.4 Server Configuration

### FastAPI CORS Configuration
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # Any origin can call our API
    allow_credentials=True,
    allow_methods=["*"],        # GET, POST, PUT, DELETE all allowed
    allow_headers=["*"],        # Any headers accepted
)
```

**Why CORS?** Cross-Origin Resource Sharing allows the frontend (served from one origin) to call the API (potentially on a different port/domain). Without CORS, browsers block cross-origin requests for security.

### Static File Serving
```python
app.mount("/static", StaticFiles(directory="static"), name="static")
```
- Serves uploaded images and CSS files
- `static/uploads/` stores user-uploaded leaf images

### Model Loading (Startup)
```python
# Done at module level — loads once when server starts
model = MultimodalEfficientNet()
model.load_state_dict(torch.load("efficientnet_multimodal_best.pth", map_location="cpu"))
model.eval()  # Set to evaluation mode (disables dropout, batch norm in eval mode)
```

---

## 4.5 Severity Assessment Logic

```python
DISEASE_INFO = {
    "Early Blight": {
        "severity_thresholds": {"low": 0.5, "medium": 0.75}
    },
    "Late Blight": {
        "severity_thresholds": {"low": 0.4, "medium": 0.65}
    },
    # ... etc
}

def get_severity(confidence, disease_name):
    thresholds = DISEASE_INFO[disease_name]["severity_thresholds"]
    if confidence < thresholds["low"]:
        return "Low"        # Model not very sure → likely mild case
    elif confidence < thresholds["medium"]:
        return "Medium"     # Moderate confidence → moderate severity
    return "High"           # High confidence → clear, severe symptoms
```

### Why Confidence = Severity?
- **Higher confidence** means the disease symptoms are very clear and pronounced in the image
- Clear, pronounced symptoms typically indicate **more advanced/severe** infection
- **Lower confidence** means the symptoms are ambiguous → likely early/mild stage

### Disease-Specific Thresholds
| Disease | Low if conf < | Medium if conf < | High if conf ≥ |
|---------|--------------|------------------|----------------|
| Early Blight | 0.50 | 0.75 | 0.75 |
| Late Blight | 0.40 | 0.65 | 0.65 |
| Leaf Mold | 0.50 | 0.70 | 0.70 |
| Septoria Leaf Spot | 0.50 | 0.72 | 0.72 |
| Yellow Leaf Curl Virus | 0.40 | 0.60 | 0.60 |

Late Blight and YLCV have **lower thresholds** because even moderate confidence warrants urgent action (these diseases are more destructive).

---

## 4.6 Database/Storage

### No Database Used
This project uses **file-based storage** instead of a database:
- **Model weights:** `.pth` files on disk
- **Uploaded images:** `static/uploads/` directory
- **Environmental data:** `env_data.csv` file
- **Disease knowledge:** Hardcoded Python dictionary (`DISEASE_INFO`)

### Why No Database?
1. **Simplicity** — single-user application, no user accounts
2. **Stateless predictions** — each prediction is independent
3. **No history** — predictions are not stored (could be added as improvement)
4. **Lightweight deployment** — no database server needed

### If We Were to Add a Database (Future Enhancement)
```
PostgreSQL Schema (proposed):
─────────────────────────────
predictions:
    id: UUID (PK)
    image_path: VARCHAR
    temperature: FLOAT
    humidity: FLOAT
    rainfall: FLOAT
    predicted_disease: VARCHAR
    confidence: FLOAT
    severity: VARCHAR
    created_at: TIMESTAMP
    user_lat: FLOAT
    user_lon: FLOAT

users:
    id: UUID (PK)
    name: VARCHAR
    location: VARCHAR
    created_at: TIMESTAMP
```

---

## 4.7 Security Considerations

### Current Security
| Feature | Status |
|---------|--------|
| File type validation | ✅ Checks image MIME type |
| File size limit | ✅ Client-side 10MB check |
| Unique filenames | ✅ UUID prevents path traversal |
| CORS | ⚠️ Allow all origins (dev mode) |
| API key | ⚠️ OpenWeatherMap key hardcoded |
| HTTPS | ❌ Not implemented (development) |
| Rate limiting | ❌ Not implemented |
| Authentication | ❌ Not implemented |
| Input sanitization | ⚠️ Basic (temperature/humidity cast to float) |

### Security Improvements Needed (Viva Answer)
1. Move API keys to **environment variables** (not hardcoded)
2. Restrict CORS to specific origins
3. Add **rate limiting** to prevent abuse
4. Add **HTTPS** for production
5. Validate file content (not just MIME type) to prevent malicious uploads
6. Add **authentication** if multi-user
