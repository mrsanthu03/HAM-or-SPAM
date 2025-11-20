# app.py
from flask import Flask, request, jsonify, render_template, send_file
import joblib, re, io, csv
from pathlib import Path
import pandas as pd
import threading, time, webbrowser

ROOT = Path(__file__).parent
# prefer improved model if present
MODEL_PATH = ROOT / 'model_improved.joblib'
if not MODEL_PATH.exists():
    MODEL_PATH = ROOT / 'model.joblib'
if not MODEL_PATH.exists():
    raise FileNotFoundError("No model found. Train and save model_improved.joblib or model.joblib")

# CSV candidates
CSV_CANDIDATES = [
    ROOT / 'messages_for_classifier.csv',
    ROOT / 'data' / 'messages_for_classifier.csv'
]

# load model
model = joblib.load(MODEL_PATH)

app = Flask(__name__, template_folder='templates', static_folder='static')

def clean_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"http\S+", "url", s)
    s = re.sub(r"\d+", "number", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# small rule-based override for obvious demo spam
SPAM_HINTS = {
    "win", "won", "prize", "free", "claim", "offer", "congratulations", "congrats",
    "call", "click", "voucher", "reward", "iphone", "lottery", "lucky", "cash", "instant"
}

def keyword_override(text: str):
    t = text.lower()
    for k in SPAM_HINTS:
        if k in t:
            return True
    return False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/load_messages', methods=['GET'])
def load_messages():
    """
    Loads the messages_for_classifier.csv (one column header 'message' or picks best text column)
    Returns JSON: { messages: [ {id, text} ... ] }
    """
    csv_path = None
    for p in CSV_CANDIDATES:
        if p.exists():
            csv_path = p
            break
    if csv_path is None:
        return jsonify({"error": "messages_for_classifier.csv not found. Place it in project root or data/"}), 404

    # try reading with common encodings
    try:
        df = pd.read_csv(csv_path, encoding='utf-8', dtype=str)
    except Exception:
        df = pd.read_csv(csv_path, encoding='latin1', dtype=str)

    # find message-like column
    cols = [c for c in df.columns]
    candidates = ['message','body','text','content','sms','contents','message_body','msg']
    found = None
    for c in cols:
        if c.lower() in candidates:
            found = c; break
    if not found:
        # pick the column with largest average length (heuristic)
        best_col = None; best_len = 0
        for c in cols:
            if pd.api.types.is_string_dtype(df[c]):
                avg = df[c].dropna().astype(str).map(len).mean() if len(df[c].dropna())>0 else 0
                if avg > best_len:
                    best_len = avg; best_col = c
        found = best_col or cols[0]

    msgs = df[found].astype(str).map(lambda s: s.strip()).replace('', pd.NA).dropna().reset_index(drop=True)
    out = []
    for i, m in enumerate(msgs):
        out.append({"id": i, "text": m})
    return jsonify({"messages": out})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json or request.form
    text = data.get('text', '')
    if not text:
        return jsonify({"error": "no text provided"}), 400

    # keyword override
    if keyword_override(text):
        return jsonify({"prediction": "SPAM", "note": "keyword_override"})

    cleaned = clean_text(text)
    pred = model.predict([cleaned])[0]
    # model predicted 1 for spam, 0 for ham — normalize to uppercase words
    label = "SPAM" if int(pred) == 1 else "HAM"
    return jsonify({"prediction": label})

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    data = request.json
    if not data:
        return jsonify({"error": "send JSON with field 'texts' or upload a CSV"}), 400

    texts = data.get('texts') or data
    if isinstance(texts, list):
        list_texts = texts
    elif isinstance(data, dict) and 'texts' in data:
        list_texts = data['texts']
    else:
        if isinstance(data, list):
            list_texts = data
        else:
            return jsonify({"error":"send JSON with field 'texts' that contains a list of messages"}), 400

    results = []
    batch_to_predict = []
    idx_map = []
    for i, t in enumerate(list_texts):
        if t is None: t = ""
        if keyword_override(t):
            results.append({"text": t, "prediction": "SPAM", "note": "keyword_override"})
        else:
            batch_to_predict.append(t)
            results.append(None)
            idx_map.append(i)
    if batch_to_predict:
        cleaned = [clean_text(s) for s in batch_to_predict]
        preds = model.predict(cleaned)
        pi = 0
        for i in range(len(results)):
            if results[i] is None:
                p = preds[pi]
                results[i] = {"text": list_texts[i], "prediction": "SPAM" if int(p)==1 else "HAM"}
                pi += 1
    return jsonify({"results": results})

@app.route('/download_spam_csv', methods=['POST'])
def download_spam_csv():
    data = request.json
    if not data or 'spam' not in data:
        return jsonify({"error":"send JSON with field 'spam' (list of messages)"}), 400
    spam_list = data['spam']
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(['message'])
    for m in spam_list:
        writer.writerow([m])
    buf.seek(0)
    return send_file(io.BytesIO(buf.getvalue().encode('utf-8')), 
                     as_attachment=True, download_name='spam_messages.csv',
                     mimetype='text/csv')

# ----------------- auto-open browser on start -----------------
def _open_browser_later(url: str, delay: float = 1.0):
    def _target():
        time.sleep(delay)
        try:
            webbrowser.open(url, new=2)
        except Exception:
            pass
    threading.Thread(target=_target, daemon=True).start()

if __name__ == '__main__':
    _open_browser_later("http://127.0.0.1:5000", delay=1.0)
    app.run(host='0.0.0.0', port=5000, debug=True)
