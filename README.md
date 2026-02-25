# CyberSight Backend – Medical AI API

**Industrial / clinical decision-support backend** for AI-powered diabetic retinopathy detection. Built with FastAPI and a Vision Transformer (ViT) model. Accepts retinal fundus images (JPG/JPEG/PNG) and returns classification with optional Explainable AI (saliency heatmap). Suitable for integration into clinical workflows and deployment as a separate model service.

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
   cd "CyberSight Backend"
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
   Copy `.env.example` to `.env` and adjust if needed (host, port, CORS, rate limit). Defaults work without a `.env` file.

6. **Model file**  
   Place your trained ViT weights at:  
   `models/DiabeticRetinopahyTrainedModel.pth`

---

## Run the API

**One way to run (use this):**

1. **Windows:** Double-click **`start_api.bat`**  
   **Or** in a terminal: `python main.py`
2. Open in browser: **http://localhost:8000/api/documentation**
3. Use **POST /predict/diabetic_retinopathy** → Choose File (image) → Execute

That’s it. The model runs inside the same app. For cloud deployment with the model as a separate service, set `USE_MODEL_API=True` in `.env` and point `MODEL_SERVICE_URL` to your model service.

---

## Database (Azure SQL) – Login & Admin

Doctor and administrator login, and admin CRUD for doctors, use **Azure SQL Database** (ODBC Driver 18).

1. **Set connection string** in `.env`:
   ```env
   DATABASE_CONNECTION_STRING=Driver={ODBC Driver 18 for SQL Server};Server=tcp:cybersight.database.windows.net,1433;Database=cybersightDb;Uid=cybersightDb;Pwd=YOUR_PASSWORD;Encrypt=yes;TrustServerCertificate=no;Connection Timeout=30;
   ```
2. **Tables**: `Doctors`, `Roles`, `UserRoles` (see your schema). Ensure `Roles` has rows: `Doctor`, `Administrator`.
3. **Set-password flow (invite doctors without password):** Run **once** the script `scripts/create_password_set_tokens_table.sql` on your database. This creates the `PasswordSetTokens` table. When an admin adds a new doctor, the system generates a 12-hour token and sends a "set your password" email (or logs the link if SMTP is not configured). Configure `FRONTEND_URL` and optionally SMTP in `.env` (see `.env.example`).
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

Runs health-check and prediction tests (prediction uses a small in-memory image).

---

## Project Structure

```
CyberSight_Backend/
├── api/                 # HTTP routes, schemas, dependencies
│   ├── admin_routes.py   # Admin CRUD for doctors
│   ├── auth_routes.py    # Login (JWT)
│   ├── routes.py         # Health, models, predict
│   ├── schemas.py        # Pydantic request/response models
│   └── dependencies.py   # Auth (require_admin, etc.)
├── config/               # Settings (env, model registry, CORS)
├── database/             # Azure SQL (db.py, connection helpers)
├── explainable_ai/       # Saliency heatmap (Explainable AI)
├── models/               # ViT model definition + .pth weights
├── services/             # Business logic
│   ├── admin_service.py  # Doctor CRUD
│   ├── auth_service.py   # Auth, password hashing
│   ├── prediction_service.py
│   └── model_api_client.py
├── utils/                # Logging, JWT, preprocessing, rate limit
├── scripts/              # Helpers (hash_password, update_doctor_password)
├── tests/                # Pytest API tests
├── main.py               # FastAPI app entry point
├── start_api.bat         # Start API (Windows)
└── requirements.txt
```

---

## License

For academic / final year project use as required by your institution.
