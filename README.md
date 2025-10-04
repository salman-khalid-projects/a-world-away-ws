# 🪐 Exoplanet Trainer — quick demo

This Streamlit app lets you **upload a CSV**, pick a target column, train a classifier (XGBoost / RandomForest / Logistic) with sensible defaults, view **metrics & feature importances**, and **export** a production‑ready model (`model.pkl` + `label_encoder.pkl` + `meta.json`). You can then **run inference** by uploading another CSV with the same feature columns.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
streamlit run exoplanet_trainer_app.py
```

## Deploy fast (pick one)
- **Streamlit Community Cloud**: push these files to a GitHub repo and deploy.
- **Hugging Face Spaces**: create a Space (Streamlit), drop the files, it will auto‑build.
- **Colab**: `pip install streamlit pyngrok` then `streamlit run exoplanet_trainer_app.py` (tunnel with ngrok).

## Expected CSV format
- Columns: any numeric features (e.g., `period_days, depth_ppm, duration_hr, sde, snr, odd_even_delta, ...`) plus a **target** column for training.
- The app auto-detects numeric vs. low‑cardinality categorical columns and encodes appropriately.
- Multi‑class or binary targets are both supported.

## Outputs
- **Classification report**, confusion matrix, ROC/PR curves (when available).
- **Feature importances** (model‑based; otherwise permutation importance).
- Downloads: `model.pkl`, `label_encoder.pkl`, `meta.json`, and prediction CSV for new data.

## Tip for NASA Space Apps demo
- Pre‑load a small curated CSV to guarantee great visuals & metrics in 10–20 seconds.
- Use the exported `model.pkl` directly in your detection web API.
