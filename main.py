import os
import joblib
import torch
import sys

# --- ML Imports ---
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sentence_transformers import SentenceTransformer

# --- Custom Transformer ---
class SentenceTransformerEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, model_name='paraphrase-multilingual-MiniLM-L12-v2'):
        self.model_name = model_name
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = SentenceTransformer(self.model_name, device=device)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.model.encode(X, show_progress_bar=False)

# --- Trick: register class for joblib ---
sys.modules["__main__"] = sys.modules[__name__]

# --- MODEL PATHS ---
SAVED_PIPELINES_DIR = "saved_pipelines"
DEPT_PIPELINE_PATH = os.path.join(SAVED_PIPELINES_DIR, "department_pipeline.joblib")
SEV_PIPELINE_PATH = os.path.join(SAVED_PIPELINES_DIR, "severity_pipeline.joblib")

# --- Load models ---
models = {}
try:
    print("Loading models...")
    models["department_pipeline"] = joblib.load(DEPT_PIPELINE_PATH)
    models["severity_pipeline"] = joblib.load(SEV_PIPELINE_PATH)
    print("✅ Models loaded successfully.")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    models["department_pipeline"] = None
    models["severity_pipeline"] = None

# --- FASTAPI APP ---
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

app = FastAPI(title="Ticket Classification API")

class TicketRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    department: str
    priority: str

@app.post("/predict", response_model=PredictionResponse)
def predict(request: TicketRequest):
    if not models["department_pipeline"] or not models["severity_pipeline"]:
        return JSONResponse(
            status_code=500,
            content={"error": "Models are not loaded. Please check server logs and restart."}
        )
    try:
        input_text = [request.text]
        dept = models["department_pipeline"].predict(input_text)[0]
        sev = models["severity_pipeline"].predict(input_text)[0]
        return PredictionResponse(department=dept, priority=sev)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
