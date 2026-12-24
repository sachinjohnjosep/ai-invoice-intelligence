# Weeks 2-4: what was built and how to check it on your laptop

Everything from the project plan is finished: EDA, Isolation Forest, three supervised models, the risk score, SHAP explanations, PDF/OCR extraction, the 5-page dashboard, the approval workflow, 207 tests and the full README with screenshots.

Open **cmd** and run these one at a time.

## 1. Get the new code
```
cd C:\Users\sachi\ai-invoice-intelligence
```
The commit history on GitHub was cleaned up, so use these two commands instead of `git pull` (they replace your local copy with the GitHub version; your generated data and database are not touched):
```
git fetch origin
```
```
git reset --hard origin/main
```

## 2. Install the new packages (SHAP, PyMuPDF, Streamlit, ...)
If you use a virtual environment, activate it first with `.venv\Scripts\activate`.
```
pip install -r requirements.txt
```

## 3. Build everything
Generates the data, loads the database, scores all invoices and makes the figures (under a minute).
```
python -m src.pipeline
```
The last line should say: `Done. Risk categories: Normal invoice: 9,507, High-risk invoice: 308, Review required: 185`

## 4. Run the tests
```
pytest
```
Expected: `207 passed` (one OCR test is skipped if Tesseract is not installed yet; that is fine).

## 5. Start the dashboard
```
streamlit run app/dashboard.py
```
Your browser opens http://localhost:8501. Things to try:
- **Overview**: the KPIs and charts.
- **Risk Analysis**: click a high-risk invoice to see its reasons and SHAP chart.
- **Invoice Management → Upload PDF**: upload `data\sample_invoices\07_possible_duplicate.pdf` (or any file in that folder). It should be saved and scored as a High-risk invoice because it is a duplicate.
- **Approval Management**: enter the access code `review2026` in the sidebar, pick an invoice and approve or reject it with a comment. It appears in the audit trail.

Stop the dashboard with `Ctrl + C` in cmd.

## 6. Optional
- Install Tesseract for scanned PDFs (see README, Installation).
- Deploy online: `docs/deployment.md`.
- Open the notebooks in Jupyter or Colab: they already contain their outputs.

## If something fails
Copy the full error from cmd and paste it in the chat.
