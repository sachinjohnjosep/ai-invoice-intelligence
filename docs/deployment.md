# Deploying the dashboard to Streamlit Community Cloud

Streamlit Community Cloud hosts public Streamlit apps for free, straight from a GitHub repository. The repository is already prepared:

| File | Purpose |
|---|---|
| `requirements.txt` | Python packages |
| `packages.txt` | system packages: Tesseract OCR with German language data |
| `.streamlit/config.toml` | theme, 10 MB upload limit, no usage statistics |
| `models/*.joblib` | trained models, so the cloud does not need to retrain |

The database and the synthetic CSV are **not** in the repository. On first start the app generates the 10,000 invoices, builds the SQLite database and scores everything (about 30-60 seconds). If the cloud uses a different scikit-learn version than the saved models, the app retrains them automatically on that first start.

## Steps
1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `sachinjohnjosep/ai-invoice-intelligence`, branch `main`, main file path `app/dashboard.py`.
4. Open **Advanced settings**:
   - Python version: **3.13** (3.12 also works).
   - Secrets: paste the line below with your own code, so the public demo does not use the default code from the README:
     ```
     review_access_code = "choose-your-own-code"
     ```
5. Click **Deploy**. When the URL is live, add it to the top of the README.

## Notes
- The cloud file system is temporary. Reviews and uploaded invoices are lost when the app restarts or sleeps. This is fine for a demo; a real deployment would use a hosted database (e.g. PostgreSQL).
- Apps sleep after a period without visitors; the first visit after that takes about a minute.
- Do not upload real invoices to the public demo.
