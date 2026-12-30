import os
import json
import math
import urllib.request
import joblib
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
HISTORY_PATH = os.path.join(BASE_DIR, "history.json")
ENV_PATH = os.path.join(BASE_DIR, ".env")

# Load .env (simple parser, no external dependency)
def _load_env():
    if not os.path.exists(ENV_PATH):
        return
    with open(ENV_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value

_load_env()

FREELMAPI_API_KEY = os.environ.get("FREELMAPI_API_KEY", "")
FREELMAPI_BASE_URL = os.environ.get("FREELMAPI_BASE_URL", "http://127.0.0.1:31415").rstrip("/")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

LABELS = {0: "FAKE", 1: "REAL"}


def _load_history():
    if not os.path.exists(HISTORY_PATH):
        return []
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_history(history):
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def _confidence_from_decision(decision_value):
    # Map decision-function distance to a 0.5–1.0 confidence score
    return 1.0 / (1.0 + math.exp(-abs(decision_value)))


def _freellmapi_request(path, payload):
    url = FREELMAPI_BASE_URL + path
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if FREELMAPI_API_KEY:
        req.add_header("Authorization", "Bearer " + FREELMAPI_API_KEY)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "text is required"}), 400

    X = vectorizer.transform([text])
    prediction = int(model.predict(X)[0])
    label = LABELS[prediction]

    # Confidence from distance to the hyperplane (SGD decision_function)
    confidence = 0.5
    if hasattr(model, "decision_function"):
        decision = float(model.decision_function(X)[0])
        confidence = _confidence_from_decision(decision)

    entry = {
        "text": text,
        "prediction": prediction,
        "label": label,
        "confidence": round(confidence, 4),
    }

    history = _load_history()
    history.insert(0, entry)
    history = history[:50]  # keep last 50
    _save_history(history)

    return jsonify(entry)


@app.route("/history", methods=["GET"])
def history():
    return jsonify(_load_history())


@app.route("/history", methods=["DELETE"])
def clear_history():
    _save_history([])
    return jsonify({"status": "cleared"})


@app.route("/fact-check", methods=["POST"])
def fact_check():
    data = request.get_json(force=True) or {}
    claim = (data.get("claim") or "").strip()
    if not claim:
        return jsonify({"error": "claim is required"}), 400

    if not FREELMAPI_API_KEY:
        return jsonify({"error": "FREELMAPI_API_KEY not set in .env"}), 500

    # 1) Web search via FreeLLMAPI /v1/search
    try:
        search_resp = _freellmapi_request("/v1/search", {"query": claim, "max_results": 5})
    except Exception as e:
        return jsonify({"error": "search failed: " + str(e)}), 502

    results = search_resp.get("results") or []
    sources = []
    for r in results:
        title = r.get("title") or ""
        url = r.get("url") or ""
        if url:
            sources.append({"title": title, "url": url})

    # Build a compact context for the AI from search results only
    context_lines = []
    for i, s in enumerate(sources, 1):
        context_lines.append(f"{i}. {s['title']} — {s['url']}")
    search_context = "\n".join(context_lines) if context_lines else "(no results found)"

    system_prompt = (
        "You are a fact-checking assistant. You will be given a claim and search results. "
        "Answer with exactly one line in this format: "
        "VERDICT: TRUE/FALSE/UNVERIFIED | REASON: <one short sentence> | SOURCES: <comma-separated urls used>. "
        "Only rely on the search results provided. Do not use outside knowledge. "
        "If the results are insufficient or conflicting, answer UNVERIFIED."
    )
    user_prompt = "CLAIM: " + claim + "\n\nSEARCH RESULTS:\n" + search_context

    # 2) AI verdict via FreeLLMAPI /v1/chat/completions
    try:
        chat_resp = _freellmapi_request("/v1/chat/completions", {
            "model": "auto",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        })
    except Exception as e:
        return jsonify({"error": "chat failed: " + str(e)}), 502

    answer = ""
    try:
        answer = chat_resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        # Fallback: try common shapes
        if isinstance(chat_resp, dict):
            answer = chat_resp.get("content") or chat_resp.get("message") or str(chat_resp)

    # Parse verdict / reason / sources
    verdict = "UNVERIFIED"
    reason = answer.strip()
    ai_sources = []
    upper = answer.upper()
    if upper.startswith("VERDICT:"):
        try:
            parts = answer.split("|")
            vpart = parts[0].strip()
            verdict = vpart.split(":", 1)[1].strip().upper()
            if len(parts) > 1:
                rpart = parts[1].strip()
                reason = rpart.split(":", 1)[1].strip() if ":" in rpart else rpart
            if len(parts) > 2:
                spart = parts[2].strip()
                src_str = spart.split(":", 1)[1].strip() if ":" in spart else ""
                ai_sources = [u.strip() for u in src_str.split(",") if u.strip()]
        except Exception:
            pass
    if verdict not in ("TRUE", "FALSE", "UNVERIFIED"):
        verdict = "UNVERIFIED"

    # 3) ML "writing style" result (separate from fact check)
    X = vectorizer.transform([claim])
    ml_prediction = int(model.predict(X)[0])
    ml_label = LABELS[ml_prediction]
    ml_confidence = 0.5
    if hasattr(model, "decision_function"):
        ml_decision = float(model.decision_function(X)[0])
        ml_confidence = _confidence_from_decision(ml_decision)

    return jsonify({
        "claim": claim,
        "verdict": verdict,
        "reason": reason,
        "sources": sources,
        "ai_sources": ai_sources,
        "writing_style": {
            "label": ml_label,
            "confidence": round(ml_confidence, 4),
        },
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
