# SMS Scam Classifier API

A FastAPI machine learning inference service for classifying SMS text messages as **Smishing (scam)** or **Legitimate (ham)**, tailored for Philippine SMS patterns (e-wallet and banking alerts, shortened links, OTP lures, currency mentions, and Tagalog/Taglish phrasing).

The API serves three pre-trained scikit-learn classifiers such as the **Multinomial Naive Bayes**, **Complement Naive Bayes**, and **Random Forest** behind a shared feature-extraction pipeline with proxy-aware rate limiting and Docker Compose support.

---
## Interactive API Docs

Once the API is running, interactive OpenAPI documentation is available at:

* **Swagger UI:** `http://localhost:8000/docs`
* **ReDoc:** `http://localhost:8000/redoc`
---

## Configuration \& Environment Variables

Configure the API via a `.env` file locally, `docker-compose.yml`, or your Render service's **Environment** settings:

|Variable| Default                         |Description|
|-|---------------------------------|-|
|`MODEL_BUNDLE_PATH`| `model/bundled_pipeline.joblib` |File path to the serialized joblib bundle containing the preprocessor, models, and target labels.|
|`PREDICT_RATE_LIMIT`| `100/minute`                    |Per-IP rate limit applied to all `POST /\*/predict` inference endpoints.|
|`DEFAULT_RATE_LIMIT`| `60/minute`                     |Per-IP rate limit applied to `GET /` and `GET /\*/parameters` metadata endpoints.|
|`REDIS_URL`| `memory://`                     |Storage backend URI for `slowapi` rate-limit counters (defaults to in-memory; supports Redis).|

### Example `.env`

```env
PREDICT_RATE_LIMIT=100/minute
DEFAULT_RATE_LIMIT=60/minute
REDIS_URL=redis://redis:6379/0
```
---

## Rate Limiting \& Reverse-Proxy Behavior

* **Tiered Quotas:** Inference endpoints (`100/minute` by default) and read-only metadata endpoints (`60/minute` by default) are enforced per client IP.
* **Reverse-Proxy IP Extraction:** When Uvicorn runs with `--proxy-headers`, client IPs are resolved from the first address in the `X-Forwarded-For` header (falling back to the direct remote address) so traffic routed through Render's load balancer is tracked per client IP.
* **Health Check Exemption:** `GET /health` is decorated with `@limiter.exempt` (and `/docs` / `/redoc` are unthrottled) so platform and Docker health checks never receive `429` responses.
* **Rate-Limit Headers \& Throttling:** Rate-limited responses include `X-RateLimit-Limit` and `X-RateLimit-Remaining` headers. Exceeding a quota returns **HTTP `429 Too Many Requests`** with a `Retry-After` header.

---

## Endpoints Overview

|Method|Endpoint| Rate Limit           |Description|
|-|-|----------------------|-|
|`GET`|`/`| `DEFAULT_RATE_LIMIT` |Service status and directory of model endpoints.|
|`GET`|`/health`| Exempt               |Health check verifying that the model bundle loaded properly.|
|`GET`|`/mnb/parameters`| `DEFAULT_RATE_LIMIT` |Trained hyperparameters for `MultinomialNB`.|
|`GET`|`/cnb/parameters`| `DEFAULT_RATE_LIMIT` |Trained hyperparameters for `ComplementNB`.|
|`GET`|`/rf/parameters`| `DEFAULT_RATE_LIMIT` |Trained hyperparameters for `RandomForestClassifier`.|
|`POST`|`/mnb/predict`| `PREDICT_RATE_LIMIT` |Classify an SMS message using `MultinomialNB`.|
|`POST`|`/cnb/predict`| `PREDICT_RATE_LIMIT` |Classify an SMS message using `ComplementNB`.|
|`POST`|`/rf/predict`| `PREDICT_RATE_LIMIT` |Classify an SMS message using `RandomForestClassifier`.|

---

## Endpoint Reference

### 1\. Service Root — `GET /`

Returns the API status and available routes for each classifier.

* **Rate Limit:** `DEFAULT_RATE_LIMIT` (`60/minute`)
* **Response (`200 OK`):**

```json
{
  "message": "SMS Scam Classifier",
  "status": "Running",
  "endpoints": {
    "multinomial_nb": {
      "predict": "/mnb/predict",
      "parameters": "/mnb/parameters"
    },
    "complement_nb": {
      "predict": "/cnb/predict",
      "parameters": "/cnb/parameters"
    },
    "random_forest": {
      "predict": "/rf/predict",
      "parameters": "/rf/parameters"
    }
  }
}
```
---

### 2\. Health Check — `GET /health`

Confirms that the model bundle is loaded and compatible with the runtime `scikit-learn` version.

* **Rate Limit:** Exempt
* **Response (`200 OK`):**

```json
{
  "status": "Running",
  "models": [
    "MultinomialNB",
    "ComplementNB",
    "RandomForestClassifier"
  ]
}
```
---

### 3\. Model Hyperparameters — `GET /{model}/parameters`

Inspect the hyperparameters of a loaded classifier. Supported `{model}` prefixes: `mnb`, `cnb`, `rf`.

* **Rate Limit:** `DEFAULT_RATE_LIMIT` (`60/minute`)

#### `GET /mnb/parameters`

```json
{
  "alpha": 0.1,
  "fit_prior": true
}
```

#### `GET /cnb/parameters`

```json
{
  "alpha": 0.1,
  "norm": false
}
```

#### `GET /rf/parameters`

```json
{
  "class_weight": null,
  "criterion": "entropy",
  "max_depth": 200,
  "max_features": "log2",
  "min_samples_split": 6,
  "min_samples_leaf": 1,
  "n_estimators": 200,
  "random_state": 42,
  "n_jobs": -1
}
```
---

### 4\. Classify SMS Message — `POST /{model}/predict`

Extracts 14 lexical/structural features from the input message, transforms them with the fitted preprocessor, and returns the predicted class and probability distribution. Supported `{model}` prefixes: `mnb`, `cnb`, `rf`.

* **Rate Limit:** `PREDICT_RATE_LIMIT` (`100/minute`)

#### Request Body (`application/json`)

|Field|Type|Constraints|Description|
|-|-|-|-|
|`sms_message`|`string`|Required, `1`–`500` characters|Raw SMS text message to classify.|

```json
{
  "sms_message": "URGENT: Your BDO account is disabled. Update OTP via bit.ly/bdo-verify now!"
}
```

#### Response Body (`200 OK`)

|Field|Type|Description|
|-|-|-|
|`model`|`string`|Classifier name (`MultinomialNB`, `ComplementNB`, or `RandomForestClassifier`).|
|`label`|`string`|Predicted class (`"Legitimate (ham)"` or `"Smishing (scam)"`).|
|`confidence`|`float`|Probability of the predicted label, rounded to 6 decimal places.|
|`probabilities`|`object`|Mapping of every target label to its predicted probability.|

```json
{
  "model": "RandomForestClassifier",
  "label": "Smishing (scam)",
  "confidence": 0.964215,
  "probabilities": {
    "Legitimate (ham)": 0.035785,
    "Smishing (scam)": 0.964215
  }
}
```

#### Example `curl` Request

```bash
curl -X POST "http://localhost:8000/rf/predict" \\
  -H "Content-Type: application/json" \\
  -d '{
    "sms\_message": "Congratulations! Nanalo ka ng P1,000,000.00, claim it via GCash at http://claim-prize.online"
  }'
```
---

## HTTP Status \& Error Codes

|Status Code|Meaning|Cause|
|-|-|-|
|`200 OK`|Success|Request succeeded and returned prediction or metadata.|
|`422 Unprocessable Entity`|Validation Error|`sms_message` is missing, empty (`""`), `null`, or longer than 500 characters.|
|`429 Too Many Requests`|Rate Limit Exceeded|Client IP exceeded `PREDICT_RATE_LIMIT` or `DEFAULT_RATE_LIMIT`.|
|`500 Internal Server Error`|Inference Error|Unexpected error during feature extraction or model prediction.|
|`503 Service Unavailable`|Model Not Ready|Model bundle failed to load or `scikit-learn` runtime version mismatched the saved bundle.|

---

## Local Development \& Testing

### 1\. Run the API Locally

Activate your virtual environment from the project root and start Uvicorn:

```bash
source .venv/Scripts/activate
uvicorn api.main:app --host 0.0.0.0 --port 8000 --proxy-headers --reload
```

### 2\. Run the Test Suite

Run `pytest` as a module from the **project root** (`sms-scam-classification`) so `api` and `src` resolve on `sys.path`:

```bash
python -m pytest api/testing.py
```

The test suite covers:

* Service root, health check, and model hyperparameter endpoints
* Feature extraction schema and indicator flags
* Prediction response contracts, boundary lengths (`1` and `500` chars), and invalid payload rejections (`422`)
* Domain smishing and legitimate SMS test cases
* Rate-limit enforcement (`429`), `X-Forwarded-For` per-IP isolation, and `/health` exemption