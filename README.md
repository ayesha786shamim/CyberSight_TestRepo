---
title: CyberSight Medical AI API
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# CyberSight Backend – Medical AI API

**Industrial / clinical decision-support backend** for AI-powered diabetic retinopathy detection. Built with FastAPI and a Vision Transformer (ViT) model. Accepts retinal fundus images (JPG/JPEG/PNG) and returns classification with optional Explainable AI (saliency heatmap). Suitable for integration into clinical workflows and deployment as a separate model service.

## Hugging Face Spaces

- Create a [Space](https://huggingface.co/new-space) with the **Docker** SDK, then connect it to this repository (or copy these files in).
- The container runs **uvicorn** on the port in the `PORT` environment variable (Hugging Face sets this, default `7860` in the `Dockerfile`).
- **Build secrets / variables (recommended):** set `DATABASE_CONNECTION_STRING` (ODBC; same shape as in `.env.example`), `SECRET_KEY`, and optionally `FRONTEND_URL`, SMTP, and `CORS_ORIGINS` (comma-separated) for your own domains. CORS to `https://<yourspace>.hf.space` is allowed when `CORS_ALLOW_HF_SPACE` is true (default).
- The API docs are at `/api/documentation` on your Space URL.
- The trained weights `models/DiabeticRetinopahyTrainedModel.pth` are large; this repo **tracks them with Git LFS** so `git push` to GitHub works for files over 100 MB. Install [Git LFS](https://git-lfs.com/) before push.

---

## Features

- **Diabetic retinopathy detection** — 5-class output (No DR, Mild, Moderate, Severe, Proliferative DR)
- **CPU-only** — no GPU required; runs on standard infrastructure
- **Explainable AI** — optional saliency heatmap and summary for clinician review
- **Strict validation** — JPG, JPEG, PNG only (extension and MIME type); configurable max size
- **Extensible** — add disease models via `config/settings.py` (`MODEL_REGISTRY`) without code changes
- **Rate limiting** — configurable requests per minute per IP
- **Structured medical disclaimer** — included with every prediction response for compliance and disclosure

---

## Requirements

- Python 3.10+
- See `requirements.txt` for dependencies (FastAPI, PyTorch CPU, timm, OpenCV, etc.)

---

## Setup

1. **Clone / open the project**
   ```bash
   cd CyberSight_Backend
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Activate venv**
   - Windows: `.\venv\Scripts\activate`
   - Linux/macOS: `source venv/bin/activate`

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Optional: environment variables**  
   Copy `.env.example` to `.env` and adjust (only `.env` holds secrets; it is not committed).

6. **Model file**  
   Place your trained ViT weights at:  
   `models/DiabeticRetinopahyTrainedModel.pth`

---

## Run the API

1. In the project root (with venv activated): `python main.py`
2. Open in browser: **http://localhost:8000/api/documentation**
3. Use **POST /predict/diabetic_retinopathy** → Choose File (image) → Execute

That’s it. The model runs inside the same app. For cloud deployment with the model as a separate service, set `USE_MODEL_API=True` in `.env` and point `MODEL_SERVICE_URL` to your model service.

---

## Database (Azure SQL) – Login & Admin

Doctor and administrator login, and admin CRUD for doctors, use **Azure SQL Database** (ODBC Driver 18).

1. **Set connection string** in `.env`:
   ```env
   DATABASE_CONNECTION_STRING=Driver={ODBC Driver 18 for SQL Server};Server=tcp:YOUR_SERVER.database.windows.net,1433;Database=YOUR_DATABASE;Uid=YOUR_USER;Pwd=YOUR_PASSWORD;Encrypt=yes;TrustServerCertificate=no;Connection Timeout=30;
   ```
2. **Tables**: `Doctors`, `Roles`, `UserRoles` (see your schema). Ensure `Roles` has rows: `Doctor`, `Administrator`.
3. **Set-password flow (invite doctors without password):** Create the `PasswordSetTokens` table if it does not exist. The commented **PasswordSetTokens** block at the end of `scripts/schema_reference.sql` shows the exact `CREATE TABLE` and index; run that section **once** on your database. When an admin adds a new doctor, the system generates a 12-hour token and sends a "set your password" email (or logs the link if SMTP is not configured). Configure `FRONTEND_URL` and optionally SMTP in `.env` (see `.env.example`).
4. **First administrator**: Insert a row into `Doctors` (with `password_hash` from bcrypt) and a row in `UserRoles` linking that doctor to the Administrator role. You can use a small script or add the first admin via an existing tool, then use "Add New Clinician" in the app to create more users.

**Auth & admin API:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/auth/login` | Login (email + password); returns JWT and user role |
| GET | `/api/v1/admin/doctors` | List doctors (admin, Bearer token) |
| POST | `/api/v1/admin/doctors` | Create doctor (admin) |
| PATCH | `/api/v1/admin/doctors/{id}` | Update or temporary block (admin) |
| POST | `/api/v1/admin/doctors/{id}/toggle-block` | Toggle block/unblock (admin) |
| DELETE | `/api/v1/admin/doctors/{id}` | Delete doctor (admin) |

---

## API Summary

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/` | Health check, version, available models |
| GET | `/api/v1/models` | List disease types (e.g. diabetic_retinopathy) |
| GET | `/api/v1/models/{disease_type}` | Model info (classes, image size) |
| POST | `/api/v1/predict/{disease_type}` | Upload image → prediction + optional explanation |
| POST | `/api/v1/predict/diabetic-retinopathy` | Shortcut for diabetic retinopathy |

**Prediction request:** `multipart/form-data` with field `file` (image). Query param `include_explanation=true` (default) adds heatmap (base64) and summary.

**Allowed file types:** JPG, JPEG, PNG only (validated by extension and MIME type). Max size 10 MB.

---

## Medical Disclaimer

This system is an **AI-assisted decision support tool** for qualified healthcare professionals. Every prediction response includes a **structured medical disclaimer** (see `MEDICAL_DISCLAIMER` in `config/settings.py`). It states that: (1) the output is not a substitute for professional diagnosis or treatment; (2) results must be interpreted by a qualified provider; (3) the system must not be used as the sole basis for clinical decisions; (4) users should seek professional advice for any medical condition. Ensure this disclaimer is displayed wherever predictions are shown.

---

## Testing

```bash
pytest tests/ -v
```

Runs API tests under `tests/` (health, model metadata, prediction path). Local runs with model weights can exercise the full predict flow; without the trained checkpoint, the predict test may be skipped depending on your environment.

---

## Project structure

Files and folders below match the repository. **Not committed** (see `.gitignore`): `.env`, `venv/`, `__pycache__/`, `logs/`. Model weights `models/DiabeticRetinopahyTrainedModel.pth` are stored with **Git LFS** (clone with a Git LFS client).

```
CyberSight_Backend/
├── .env.example              # Template for .env (copy and fill secrets)
├── .gitignore
├── README.md
├── main.py                    # FastAPI app: lifespan, CORS, rate limit, routers
├── requirements.txt
│
├── api/                       # HTTP layer
│   ├── __init__.py
│   ├── admin_routes.py        # Admin CRUD (doctors)
│   ├── auth_routes.py         # Login (JWT)
│   ├── dependencies.py        # require_admin, etc.
│   ├── routes.py              # Health, models, predict
│   └── schemas.py             # Pydantic models
│
├── config/
│   ├── __init__.py
│   └── settings.py            # Settings, MODEL_REGISTRY, disclaimers
│
├── database/
│   ├── __init__.py
│   └── db.py                  # Azure SQL (pyodbc)
│
├── explainable_ai/
│   ├── __init__.py
│   └── saliency.py            # Saliency / XAI helpers
│
├── models/
│   ├── __init__.py
│   ├── vision_transformer.py  # ViT + checkpoint loading
│   └── DiabeticRetinopahyTrainedModel.pth   # not in git; add locally
│
├── services/                  # Business logic
│   ├── __init__.py
│   ├── admin_service.py
│   ├── auth_service.py
│   ├── email_service.py
│   ├── model_api_client.py     # When USE_MODEL_API=True
│   ├── password_set_service.py
│   └── prediction_service.py
│
├── utils/
│   ├── __init__.py
│   ├── app_logger.py
│   ├── fundus_validator.py     # CLIP / fundus checks
│   ├── jwt_utils.py
│   ├── preprocessing.py
│   └── rate_limit.py
│
├── scripts/                    # One-off / reference utilities
│   ├── hash_password.py
│   ├── schema_reference.sql    # Table snippets incl. PasswordSetTokens
│   ├── test_explainability.py
│   └── update_doctor_password.py
│
└── tests/
    ├── conftest.py
    └── test_api.py
```
