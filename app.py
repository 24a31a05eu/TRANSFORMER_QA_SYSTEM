import io
import re
import time
import traceback
from collections import Counter

from docx import Document
from flask import Flask, jsonify, redirect, render_template, request
from pypdf import PdfReader
from transformers import pipeline
from werkzeug.exceptions import HTTPException

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
MAX_CHARS = 150_000
GUARD = 30.0
NOT_FOUND = "⚠️ Reliable answer not found in the provided context."
JSON_ROUTES = ("/ask", "/generate_questions", "/extract_file", "/metrics")

MODELS = {
    "DeBERTa-v3": {"id": "deepset/deberta-v3-base-squad2", "squad2": True},
    "RoBERTa-Base": {"id": "deepset/roberta-base-squad2", "squad2": True},
    "DistilBERT": {"id": "distilbert-base-cased-distilled-squad", "squad2": False},
}
BEST = "DeBERTa-v3"

# Reference values from Hugging Face model cards (verify before presenting).
# DistilBERT's card reports SQuAD v1.1. Speed index is a rough relative estimate, 100 = fastest.
BENCH = {
    "DeBERTa-v3": {"f1": 91.2, "em": 88.1, "speed": 40, "params": "184M", "attention": "Disentangled (content + position)", "dataset": "SQuAD v2.0"},
    "RoBERTa-Base": {"f1": 82.9, "em": 79.9, "speed": 60, "params": "125M", "attention": "Standard self-attention, dynamic masking", "dataset": "SQuAD v2.0"},
    "DistilBERT": {"f1": 87.1, "em": 79.1, "speed": 100, "params": "66M", "attention": "Distilled 6-layer self-attention", "dataset": "SQuAD v1.1"},
}
SESSION = {n: {"count": 0, "lat": 0.0, "conf": 0.0} for n in MODELS}
STOP = set("the a an and or of to in on for with is are was were be by as at from that this it its their his her which who what when where how not but can may will has have had into than then also such these those there been being over under about between during after before more most other some any each both use used using".split())

PIPES, LOAD_ERRORS = {}, {}
print("Loading models (first run downloads ~1.5 GB)...")
for _name, _cfg in MODELS.items():
    try:
        PIPES[_name] = pipeline("question-answering", model=_cfg["id"], tokenizer=_cfg["id"], device=-1)
        print(f"  loaded {_name}")
    except Exception as exc:
        LOAD_ERRORS[_name] = f"{type(exc).__name__}: {exc}"
        print(f"  FAILED {_name}: {LOAD_ERRORS[_name]}")
print("Startup complete.")

@app.errorhandler(Exception)
def handle_error(exc):
    if isinstance(exc, HTTPException):
        return jsonify({"error": f"{exc.name}: {exc.description}"}), exc.code
    traceback.print_exc()
    return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

@app.before_request
def keep_json_off_address_bar():
    if request.path in JSON_ROUTES and request.headers.get("X-Requested-With") != "fetch":
        return redirect("/")

def clean(text):
    text = str(text or "").replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()[:MAX_CHARS]

def extract(f):
    name, data = (f.filename or "").lower(), f.read()
    if name.endswith(".pdf"):
        parts = []
        for page in PdfReader(io.BytesIO(data)).pages:
            try:
                parts.append(page.extract_text() or "")
            except Exception:
                continue
            if sum(map(len, parts)) > MAX_CHARS:
                break
        return clean("\n".join(parts))
    if name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        parts += [" ".join(c.text for c in row.cells) for t in doc.tables for row in t.rows]
        return clean("\n".join(parts))
    if name.endswith(".txt"):
        return clean(data.decode("utf-8", errors="ignore"))
    raise ValueError("Supported file types: .pdf, .txt, .docx")

def trust(conf):
    if conf >= 75:
        return "high", "🟢 High Trust (Verified)"
    if conf >= GUARD:
        return "mid", "🟡 Moderate Confidence"
    return "low", "🔴 Hallucination Guard Triggered (Not Found in Context)"

def make_questions(text):
    caps = Counter(w for w in re.findall(r"\b[A-Z][A-Za-z\-]{2,}\b", text) if w.lower() not in STOP)
    freq = Counter(w.lower() for w in re.findall(r"\b[A-Za-z][A-Za-z\-]{3,}\b", text) if w.lower() not in STOP)
    terms = list(dict.fromkeys([w for w, _ in caps.most_common(6)] or [w for w, _ in freq.most_common(6)]))
    if len(terms) < 2:
        raise ValueError("Not enough text to suggest questions. Add more content.")
    numeric = [s for s in re.split(r"(?<=[.!?])\s+", text) if re.search(r"\d", s)]
    subject = terms[0]
    if numeric:
        m = re.search(r"\b[A-Z][A-Za-z\-]{2,}\b", numeric[0])
        subject = m.group(0) if m else terms[0]
    return [
        f"What is {terms[0]}?",
        f"What number or amount is mentioned in relation to {subject}?" if numeric else f"What does the text say about {terms[1]}?",
        f"How does {terms[0]} differ from {terms[1]}, and why does it matter?",
    ]

def run_model(name, question, context):
    if name not in PIPES:
        return {"answer": f"Model unavailable: {LOAD_ERRORS.get(name, 'not loaded')}", "confidence": 0.0, "time": 0.0,
                "found": False, "level": "low", "label": trust(0)[1], "start": None, "end": None}
    t0 = time.perf_counter()
    try:
        out = PIPES[name](question=question, context=context, handle_impossible_answer=MODELS[name]["squad2"],
                          max_answer_len=100, max_seq_len=512, doc_stride=128)
        conf = round(float(out.get("score", 0.0)) * 100, 2)
        answer = str(out.get("answer") or "").strip()
        level, label = trust(conf)
        found = bool(answer) and conf >= GUARD
        return {"answer": answer if found else NOT_FOUND, "confidence": conf, "time": round(time.perf_counter() - t0, 3),
                "found": found, "level": level, "label": label,
                "start": int(out["start"]) if found else None, "end": int(out["end"]) if found else None}
    except Exception as exc:
        return {"answer": f"Model error: {type(exc).__name__}: {exc}", "confidence": 0.0,
                "time": round(time.perf_counter() - t0, 3), "found": False, "level": "low",
                "label": trust(0)[1], "start": None, "end": None}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/metrics")
def metrics():
    return jsonify({"best": BEST, "bench": BENCH})

@app.route("/extract_file", methods=["POST"])
def extract_file():
    try:
        f = request.files.get("file")
        if not f or not f.filename:
            return jsonify({"error": "No file received."}), 400
        text = extract(f)
        if len(text) < 20:
            return jsonify({"error": "No readable text found (scanned PDFs have no text layer)."}), 400
        return jsonify({"text": text, "name": f.filename, "chars": len(text)})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400 if isinstance(exc, ValueError) else 500

@app.route("/generate_questions", methods=["POST"])
def generate_questions():
    try:
        text = clean((request.get_json(silent=True) or {}).get("context"))
        if len(text) < 50:
            return jsonify({"error": "Add at least a short paragraph first."}), 400
        return jsonify({"questions": make_questions(text)})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400 if isinstance(exc, ValueError) else 500

@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.get_json(silent=True) or {}
        question = str(data.get("question") or "").strip()[:500]
        context = clean(data.get("context"))
        if not question:
            return jsonify({"error": "Please enter a question."}), 400
        if len(context) < 20:
            return jsonify({"error": "Please add context text or upload a file."}), 400
        results = {name: run_model(name, question, context) for name in MODELS}
        for name, r in results.items():
            s = SESSION[name]
            s["count"] += 1
            s["lat"] += r["time"]
            s["conf"] += r["confidence"]
        session = {n: {"questions": s["count"], "avg_latency": round(s["lat"] / s["count"], 3),
                       "avg_confidence": round(s["conf"] / s["count"], 2)} for n, s in SESSION.items()}
        return jsonify({"best": BEST, "context": context, "results": results, "session": session})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
