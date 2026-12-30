# Fake News Detection

A simple Flask web app that detects whether a news article is REAL or FAKE using a trained scikit-learn model (SGD Classifier, ~96.6% accuracy), plus a Live Fact Check feature powered by a local FreeLLMAPI instance (web search + AI verdict).

## Features
- Paste any news text → get REAL / FAKE prediction with confidence.
- Live Fact Check → web-search a claim, get TRUE / FALSE / UNVERIFIED verdict with source links.
- Writing Style → ML model result shown separately as "writing style".
- Prediction history (last 50 entries) saved locally in `history.json`.
- Model accuracy comparison section (SGD 96.59%, Logistic Regression 94.73%, Naive Bayes 85.80%).
- Dark mode, mobile-friendly UI.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the model (requires `wel_fake.csv` in this folder):
   ```bash
   python train_welfake.py
   ```
3. (Optional) Configure Live Fact Check: create `.env`:
   ```
   FREELMAPI_API_KEY=your_key
   FREELMAPI_BASE_URL=http://127.0.0.1:31415
   ```
4. Run:
   ```bash
   python app.py
   ```
   or double-click `run.bat`. Open http://127.0.0.1:5000

## Dataset Credit
Uses the WELFake dataset (`davanstrien/WELFake` on Hugging Face). Label 0 = FAKE, label 1 = REAL. The dataset is not included in this repository due to size; download it separately.

## Limitations
- This is a basic ML model trained on a specific dataset; real-world news varies widely.
- Fact Check relies on a locally running FreeLLMAPI instance and external search results.
- Not a substitute for professional fact-checking or journalism.