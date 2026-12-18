# MigraineGuardian

**Your Personalized Migraine Early-Warning System.**

MigraineGuardian is a full-stack predictive migraine wellness platform that combines daily lifestyle check-ins, Perceived Stress Scale (PSS-10) assessments, explainable machine learning (SHAP), and optional environmental weather context to provide personalized migraine risk awareness and early-warning insights.

> **Disclaimer:** MigraineGuardian is intended strictly for personal wellness awareness, lifestyle tracking, and decision support. It is **not** a medical device and does not provide medical diagnosis, clinical advice, or treatment.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Machine Learning Approach](#machine-learning-approach)
- [Project Folder Structure](#project-folder-structure)
- [Installation and Setup](#installation-and-setup)
- [How to Run the Project](#how-to-run-the-project)
- [Environment Variables Configuration](#environment-variables-configuration)
- [API Documentation](#api-documentation)
- [Future Enhancements](#future-enhancements)
- [Disclaimer](#disclaimer)
- [Contributors](#contributors)

---

## Project Overview

MigraineGuardian helps individuals track everyday lifestyle triggers—such as sleep duration and quality, perceived stress, hydration, mood, and screen time—alongside their personal baseline. Using a three-tier architecture (React frontend, Node.js/Express API gateway with Firebase integration, and a Python/FastAPI machine learning service), the platform computes a 0–100 migraine risk score, categorizes risk levels (`Low`, `Moderate`, `High`), explains contributing factors using SHAP (SHapley Additive exPlanations), and surfaces actionable wellness focus areas.

---

## Problem Statement

Migraine episodes are often preceded by subtle, cumulative shifts in sleep, stress, hydration, sensory strain, and environmental conditions. Many individuals only recognize these patterns after an attack begins. Traditional static tracking logs record past symptoms but rarely offer interpretable, personalized early-warning signals based on a user's own lifestyle baseline.

---

## Project Objectives

- Provide a calm, accessible daily check-in workflow for logging lifestyle factors (`sleep_hours`, `sleep_quality`, `daily_stress`, `mood`, `screen_time`, `hydration`).
- Establish personal baselines through onboarding and standardized **PSS-10 (Perceived Stress Scale)** assessments.
- Deliver personalized migraine risk predictions (`Low`, `Moderate`, `High`) via a dedicated FastAPI ML microservice.
- Explain *why* a risk score changed using **SHAP** feature attributions and non-alarmist wellness focus areas.
- Persist user profiles, check-ins, PSS history, weather records, and chat sessions securely per authenticated user in **Cloud Firestore**.

---

## Key Features

- **Firebase Authentication & Guest Mode:** Email/password and Google Sign-In via Firebase Auth, with guest/demo exploration support and strict per-user data isolation.
- **3-Step Onboarding & Personal Baseline:** Captures initial trigger sensitivity, episode frequency, and baseline sleep/stress metrics.
- **Daily Lifestyle Check-In:** 60-second daily logging of sleep hours, sleep quality, daily stress, mood, screen time, and hydration, with 30-day history tracking.
- **PSS-10 Stress Assessment:** Built-in 10-item Perceived Stress Scale evaluation with score history.
- **Predictive Risk Analysis & XAI (SHAP):** Calculates a 0–100 migraine risk probability score, identifies elevated factors (`alert`, `warning`, `stable`), and returns SHAP feature attributions (`increases_risk` / `decreases_risk`).
- **Weather Context & Usual Location:** Geocoding, current weather, and 1–3 day historical weather lookups stored per user, supporting barometric pressure and temperature context.
- **Longitudinal Analytics & PDF Reports:** Interactive Recharts visualizations and client-side PDF report export (`jspdf`) for sharing lifestyle summaries.
- **Guardian AI Wellness Chat:** Multi-session educational chatbot backed by a RAG service proxy with Firestore conversation persistence.
- **Multilingual UI:** Internationalization support (`en`, `hi`, `mr`) and dark/light theme toggling.

---

## System Architecture

MigraineGuardian is organized into three decoupled services:

1. **Frontend (`frontend/`):** React 18 + Vite 6 SPA handling UI, routing, Firebase Auth client tokens, Recharts analytics, and PDF exports.
2. **Backend API Gateway (`backend/`):** Node.js + Express server verifying Firebase ID tokens, persisting user data in Cloud Firestore, proxying weather/RAG requests, and orchestrating ML predictions with cold-start retry handling.
3. **ML Microservice (`ml-service/`):** Python + FastAPI service loading serialized scikit-learn pipelines (`.pkl`), running inference, computing SHAP explanations, and generating wellness focus areas.

```mermaid
flowchart LR
    User["User Browser"] --> FE["React + Vite Frontend\n(Firebase Auth Client)"]
    FE -->|HTTPS + Firebase ID Token| BE["Node.js + Express Gateway\n(:5001)"]
    BE -->|Verify Token & Read/Write| FB["Firebase Admin & Cloud Firestore"]
    BE -->|POST /predict & /explain| ML["Python FastAPI ML Service\n(:8000)"]
    ML -->|Inference & Attributions| Models["Scikit-Learn Pipelines (.pkl)\n+ SHAP Explainer"]
    BE -->|Weather Lookup| Weather["Weather API Service"]
    BE -->|Chat Proxy| RAG["RAG Chatbot Service"]
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 18, Vite 6, React Router v6, Tailwind CSS v3, Framer Motion, Lucide React, Recharts, jsPDF, React Markdown |
| **Backend Gateway** | Node.js (ESM), Express 4, `cors`, `dotenv`, `firebase-admin` |
| **ML Microservice** | Python, FastAPI, Uvicorn, Pydantic v2, scikit-learn `1.6.1`, pandas, NumPy, joblib, SHAP, pytest, httpx |
| **Auth & Database** | Firebase Authentication, Cloud Firestore |
| **Deployment Configs** | Firebase Hosting (`firebase.json`), Render (`render.yaml`), Vercel (`frontend/vercel.json`), Docker (`ml-service/Dockerfile`) |

---

## Machine Learning Approach

The `ml-service/` module uses serialized `scikit-learn` pipelines and SHAP explainability:

- **Production Lifestyle Model (`MODEL_A_LIFESTYLE_BASELINE`):** Loaded from `ml-service/app/models/model_a_final_pipeline.pkl` (with fallback to `migraine_pipeline.pkl`). Evaluates core lifestyle inputs: `sleep_hours`, `mood_level`, `stress_level`, `hydration_level`, and `screen_time`.
- **Experimental Weather-Aware Model (`MODEL_B_WEATHER_AWARE`):** Optional experimental pipeline (`ml-service/data/models/migraine_weather_pipeline_experimental.pkl`) controlled by `WEATHER_MODEL_ENABLED` (defaults to `False` in `app/core/config.py`, as it is trained on synthetic weather data and is not clinically validated).
- **Risk Thresholds:** Probability scores (`0–100`) map to `Low` (`< 35.0`), `Moderate` (`35.0–65.0`), and `High` (`> 65.0`).
- **Explainability (XAI):** `shap_explainer.py` computes per-feature SHAP attributions (`increases_risk` vs `decreases_risk`), paired with baseline comparisons (`elevatedFactors`) and actionable `focusAreas` from `recommendation_engine.py`.

---

## Project Folder Structure

```text
MigraineGuardian-main/
├── .firebaserc                  # Firebase project alias (migraineguardian)
├── .gitignore                   # Git exclusion rules
├── BACKEND_REQUIREMENTS.md      # Backend architecture & specification notes
├── DEPLOY_FIREBASE.md           # Firebase Hosting deployment guide
├── firebase.json                # Firebase Hosting rewrite & cache headers
├── render.yaml                  # Render static site deployment config
├── start-dev.ps1                # Windows helper to launch all services locally
├── start-ml.ps1                 # Windows helper to launch FastAPI ML service
├── backend/
│   ├── .env.example             # Backend environment variable template
│   ├── package.json             # Express & Firebase Admin dependencies
│   └── src/
│       ├── app.js               # Express app, CORS, health proxies, route mounting
│       ├── index.js             # Server entry point
│       ├── config/              # Firebase Admin SDK initialization
│       ├── controllers/         # Route handlers (user, checkin, pss, prediction, weather, chat)
│       ├── middleware/          # Firebase token verification & error handling
│       ├── routes/              # API route definitions
│       └── services/            # Firestore, ML inference, and weather services
├── frontend/
│   ├── .env.example             # Frontend environment variable template
│   ├── package.json             # React, Vite, Tailwind, Recharts, Firebase SDK
│   ├── vercel.json              # Vercel SPA rewrite configuration
│   └── src/
│       ├── config/              # Firebase Web SDK setup
│       ├── components/          # UI primitives and layout components
│       ├── context/             # Chat, I18n, and Theme contexts
│       ├── hooks/               # Custom React hooks
│       ├── i18n/                # English, Hindi, and Marathi translations
│       ├── layouts/             # Public, Auth, and App layouts
│       ├── pages/               # Routed application pages
│       ├── services/            # API client and domain service wrappers
│       └── utils/               # Formatters, PSS calculator, XAI helpers
└── ml-service/
    ├── Dockerfile               # Container definition for ML service
    ├── requirements.txt         # Python ML & FastAPI dependencies
    ├── Model_A.ipynb            # Model A training notebook
    ├── app/
    │   ├── main.py              # FastAPI app, lifespan model loader, /live, /ready, /health
    │   ├── api/                 # /predict and /explain endpoints
    │   ├── core/                # Pydantic settings & thresholds
    │   ├── models/              # Serialized .pkl model pipelines
    │   └── services/            # Feature engineering, risk calculator, SHAP, recommendations
    ├── data/                    # Datasets, experimental models, and JSON reports
    ├── scripts/                 # Training, evaluation, and audit scripts
    └── tests/                   # Pytest unit and integration tests
```

---

## Installation and Setup

### Prerequisites

- **Node.js** (v18+ recommended) and **npm**
- **Python** (3.10+ recommended) and **pip**
- A **Firebase** project with Authentication and Cloud Firestore enabled

### 1. Clone the Repository

```bash
git clone https://github.com/Sakshii0204/MigraineGuardian.git
cd MigraineGuardian
```

### 2. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

### 3. Install Backend Dependencies

```bash
cd backend
npm install
cd ..
```

### 4. Install ML Service Dependencies

```bash
cd ml-service
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cd ..
```

---

## How to Run the Project

### Option A: Run Each Service Manually (3 Terminals)

1. **Start the ML Service (Port `8000`):**
   ```bash
   cd ml-service
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

2. **Start the Backend API Gateway (Port `5001`):**
   ```bash
   cd backend
   npm run dev
   ```

3. **Start the Frontend Dev Server:**
   ```bash
   cd frontend
   npm run dev
   ```

### Option B: Windows PowerShell Helper Scripts

From the project root on Windows:

```powershell
# Start ML service only
powershell -ExecutionPolicy Bypass -File start-ml.ps1

# Start full local dev stack
powershell -ExecutionPolicy Bypass -File start-dev.ps1
```

### Running ML Service Tests

```bash
cd ml-service
pytest
```

---

## Environment Variables Configuration

Copy each `.env.example` to `.env` in its respective folder and supply your own values. **Never commit `.env` files or Firebase service account JSON keys.**

### Backend (`backend/.env`)

Based on `backend/.env.example`:

| Variable | Description | Example / Default |
| :--- | :--- | :--- |
| `PORT` | Express server port | `5001` |
| `CLIENT_ORIGIN` | Comma-separated allowed CORS origins | `http://localhost:3000,https://migraineguardian.vercel.app` |
| `ML_SERVICE_URL` | FastAPI ML service base URL | `http://127.0.0.1:8000` |
| `ML_RETRY_MAX_DURATION_MS` | Max retry window for ML cold starts | `70000` |
| `ML_REQUEST_TIMEOUT_MS` | ML HTTP request timeout (ms) | `65000` |
| `RAG_SERVICE_URL` | External RAG chatbot endpoint | `https://migraine-rag-chatbot.onrender.com/api/chat` |
| `FIREBASE_SERVICE_ACCOUNT_KEY_PATH` | Path to Firebase service account JSON | `./config/firebase-service-account.json` |
| `FIREBASE_PROJECT_ID` | Firebase project ID (env-var alternative) | `your-firebase-project-id` |
| `FIREBASE_CLIENT_EMAIL` | Firebase service account email | `firebase-adminsdk-xxxxx@...` |
| `FIREBASE_PRIVATE_KEY` | Firebase private key (`\n` escaped) | `"-----BEGIN PRIVATE KEY-----\n..."` |

### Frontend (`frontend/.env`)

Based on `frontend/.env.example`:

| Variable | Description | Example / Default |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | Backend API gateway base URL | `http://localhost:5001/api` |
| `VITE_RAG_API_URL` | RAG health/proxy base URL | `http://localhost:5001` |
| `VITE_CHATBOT_API_URL` | Direct RAG chatbot endpoint | `https://migraine-rag-chatbot.onrender.com/api/chat` |
| `VITE_FIREBASE_API_KEY` | Firebase Web API key | `your-firebase-web-api-key` |
| `VITE_FIREBASE_AUTH_DOMAIN` | Firebase Auth domain | `migraineguardian.firebaseapp.com` |
| `VITE_FIREBASE_PROJECT_ID` | Firebase project ID | `migraineguardian` |
| `VITE_FIREBASE_STORAGE_BUCKET` | Firebase storage bucket | `migraineguardian.appspot.com` |
| `VITE_FIREBASE_MESSAGING_SENDER_ID` | Firebase sender ID | `123456789` |
| `VITE_FIREBASE_APP_ID` | Firebase web app ID | `1:123456789:web:abcdef` |

---

## API Documentation

### Backend Express Gateway (`/api/*`)

Protected routes require a Firebase ID token in the `Authorization: Bearer <token>` header.

| Domain | Method & Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| **Health** | `GET /api/health` | Public | Gateway & Firestore readiness check |
| **Health** | `GET /api/ml-health` | Public | Proxies FastAPI `/health` (`?check_inference=true`) |
| **Health** | `GET /api/chat-health` | Public | Proxies RAG chatbot `/health` |
| **User** | `GET /api/user/profile` | Required | Retrieve authenticated user profile |
| **User** | `PATCH /api/user/profile` | Required | Update user profile in Firestore |
| **Check-Ins** | `POST /api/checkins/today` | Required | Submit or update today's lifestyle log |
| **Check-Ins** | `GET /api/checkins/today` | Required | Retrieve today's check-in entry |
| **Check-Ins** | `GET /api/checkins/history` | Required | Retrieve 30-day check-in history |
| **PSS-10** | `GET /api/pss/questions` | Public | Retrieve PSS-10 question definitions |
| **PSS-10** | `POST /api/pss/submit` | Required | Submit answers & compute PSS-10 score |
| **PSS-10** | `GET /api/pss/latest` | Required | Retrieve latest PSS assessment |
| **PSS-10** | `GET /api/pss/history` | Required | Retrieve PSS assessment history |
| **Predictions** | `GET /api/predictions/today` | Required | Get today's risk score (`?recalculate=true`) |
| **Predictions** | `POST /api/predictions/recalculate` | Required | Recalculate today's prediction |
| **Predictions** | `POST /api/predictions/morning` | Required | Submit morning prediction check-in |
| **Weather** | `POST /api/weather/current` | Required | Fetch & save weather for coordinates |
| **Weather** | `GET /api/weather/today` | Required | Retrieve today's weather record |
| **Weather** | `GET /api/weather/history` | Required | Retrieve saved weather history |
| **Weather** | `GET /api/weather/geocode` | Required | Search city/location by name |
| **Weather** | `POST /api/weather/historical` | Required | Fetch past 1–3 days historical weather |
| **Weather** | `GET / POST /api/weather/usual-location` | Required | Get or save user's usual location |
| **Chat** | `GET /api/chat/sessions` | Required | List user's chat sessions |
| **Chat** | `GET / POST / DELETE /api/chat/history` | Required | Read, save, or delete chat history |
| **Chat** | `POST /api/chat/message` | Optional | Send message to RAG educational chatbot |

### FastAPI ML Service (`:8000`)

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /live` | Process liveness probe |
| `GET /ready` | Model readiness probe (`200` only when `.pkl` model is loaded) |
| `GET /health` | Detailed health & optional dry-run inference (`?check_inference=true`) |
| `POST /predict` | Returns `score` (0–100), `level` (`Low` / `Moderate` / `High`), `model_used`, `elevatedFactors`, `xai` (SHAP), and `focusAreas` |
| `POST /explain` | Returns detailed SHAP attributions (`risk_increasing_factors`, `risk_decreasing_factors`), `elevatedFactors`, and `focusAreas` |

---

## Future Enhancements

- Clinical validation and calibration of the weather-aware model (`MODEL_B_WEATHER_AWARE`) on real longitudinal user-reported migraine outcomes.
- Automated wearable and sleep-tracker integrations to reduce manual daily check-in friction.
- Proactive push/email early-warning notifications when consecutive risk elevation patterns are detected.

---

## Disclaimer

MigraineGuardian is an informational wellness and lifestyle-tracking application. Risk scores, SHAP factor explanations, and AI chat responses are provided solely for personal awareness and educational support. They do **not** constitute medical advice, clinical diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns or migraine management.

---

## Contributors

- **Sakshi Pawar** ([@Sakshii0204](https://github.com/Sakshii0204))
