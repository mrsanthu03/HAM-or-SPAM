# app_fastapi.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib, re
from pathlib import Path
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / 'model_improved.joblib'
if not MODEL_PATH.exists():
    MODEL_PATH = ROOT / 'model.joblib'
if not MODEL_PATH.exists():
    raise FileNotFoundError("No model found. Train and save model_improved.joblib or model.joblib")
model = joblib.load(MODEL_PATH)

app = FastAPI()
templates = Jinja2Templates(directory=str(ROOT / "templates"))

def clean_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"http\S+", "url", s)
    s = re.sub(r"\d+", "number", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

class TextItem(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
def predict(item: TextItem):
    if not item.text:
        raise HTTPException(status_code=400, detail="No text provided")
    cleaned = clean_text(item.text)
    pred = model.predict([cleaned])[0]
    return {"prediction": "spam" if pred==1 else "ham"}

@app.post("/predict_batch")
def predict_batch(items: list[TextItem]):
    texts = [clean_text(i.text) for i in items]
    preds = model.predict(texts)
    return {"predictions": ['spam' if p==1 else 'ham' for p in preds]}
