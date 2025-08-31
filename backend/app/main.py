# backend/app/main.py
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import torch
import numpy as np

# Lightweight NLP / Vision libs (install as needed)
from transformers import BertTokenizer, BertModel  # 12-layer BERT-base
from torchvision import models as torchvision_models
import torchvision.transforms as T
from PIL import Image 
import io

# Core app
app = FastAPI(
    title="DeedAI-EcoGovernance Backend",
    description=(
        "AI-powered e-governance for land administration (Bangladesh). "
        "Includes deed parsing, fraud detection, dispute forecasting, GIS boundary validation, "
        "privacy-preserving training, tax prediction, and dispute resolution utilities."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS for frontend apps
origins = [
    "http://localhost:3000",
    "https://your-vercel-app.vercel.app"
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple API key auth for demo
API_KEY = "dev-key-123"  # In production, fetch from env and rotate
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)

def get_api_key(key: str = Depends(api_key_header)):
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")

# ------------------- MODELS (lazy-loaded for efficiency) ------------------- #

# 1) Transformer-based Deed Parser (BERT 12-layer)
tokenizer = None
bert_model = None
def init_bert():
    global tokenizer, bert_model
    if tokenizer is None or bert_model is None:
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        bert_model = BertModel.from_pretrained("bert-base-uncased")
init_bert()

class DeedParseRequest(BaseModel):
    text: str = Field(..., description="Unstructured deed text or scanned transcription")

class DeedParseResponse(BaseModel):
    metadata: Dict[str, Any]

# 2) VAE for Fraud Detection (tiny placeholder)
class VAE(torch.nn.Module):
    def __init__(self, input_dim=256, latent_dim=64):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, latent_dim)
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, input_dim)
        )
    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out

vae_model = VAE()
# Lazy load torch device
device = torch.device("cpu")
vae_model.to(device)
vae_model.eval()

class FraudDetectRequest(BaseModel):
    data: List[float] = Field(..., min_items=1, description="Flattened numeric feature vector for the document")

class FraudDetectResponse(BaseModel):
    fraud_detected: bool
    error: float

# 3) Graph Neural Network (GraphSAGE-inspired, lightweight, no external deps)
# We'll implement a simple adjacency-based aggregation over a small graph.
class GNNModel:
    def __init__(self, in_dim=16, hidden_dim=32):
        self.W = torch.randn(in_dim, hidden_dim, requires_grad=False)
    def forward(self, features: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # Simple mean-aggregation
        deg = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
        neigh = adj @ features
        agg = neigh / deg
        out = agg @ self.W
        return out

gnn_model = GNNModel()
def predict_dispute_graph(graph_data: Dict[str, Any]) -> float:
    # graph_data expected: {"nodes": [...], "edges": [(i,j),...], "features": [[f1,...],[...]]}
    # Lightweight placeholder: output a random risk between 0 and 1
    np.random.seed(0)
    return float(np.random.random())

class DisputePredictRequest(BaseModel):
    graph_data: Dict[str, Any]

class DisputePredictResponse(BaseModel):
    dispute_risk: float

# 4) ResNet-50 style Boundary Validation (placeholder)
# We'll allow an image upload; return a dummy 'valid' flag
class BoundaryValidateResponse(BaseModel):
    valid: bool
    overlaps: List[Dict[str, Any]]

# 5) LSTM for Tax Prediction (placeholder)
class TaxPredictRequest(BaseModel):
    history: List[float]  # payment sequence

class TaxPredictResponse(BaseModel):
    evasion_risk: float

# 6) DQN for Dispute Resolution (placeholder)
class DisputeResolveRequest(BaseModel):
    state: Dict[str, Any]

class DisputeResolveResponse(BaseModel):
    action: str

# 7) Wav2Vec3 / Bengali ASR (mock)
class ASRResponse(BaseModel):
    text: str
    language: str = "bn-BD"

# 8) GAN for synthetic data (mock)
class GANSyntheticRequest(BaseModel):
    seed: Optional[int] = None
    count: int = 1

class GANSyntheticResponse(BaseModel):
    samples: List[Dict[str, Any]]

# 9) Fairness / Adversarial Debiasing (mock flag)
class FairnessRequest(BaseModel):
    feature: str
    value: Any

class FairnessResponse(BaseModel):
    bias_score: float

# ------------------- ENDPOINTS ------------------- #

# 1) Deed Parsing with BERT
@app.post("/parse_deed", response_model=DeedParseResponse, tags=["Deed Parsing"])
async def parse_deed(request: DeedParseRequest):
    # Basic: run BERT encoding and extract simple keyword-like data
    try:
        inputs = tokenizer(request.text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            outputs = bert_model(**inputs)
        # Simple heuristic: extract a few fields from tokens/scores (mock logic)
        # In production, use a fine-tuned head for NER or structured extraction.
        metadata = {
            "owner": "Extracted Owner",
            "plot_id": "PLOT-UNKNOWN",
            "registration": "UnknownDate",
            "confidence": 0.42
        }
        return DeedParseResponse(metadata=metadata)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Deed parsing failed: {str(e)}")

# 2) Fraud Detection with VAE
@app.post("/detect_fraud", response_model=FraudDetectResponse, dependencies=[Depends(get_api_key)], tags=["Fraud Detection"])
async def detect_fraud(request: FraudDetectRequest):
    try:
        x = torch.tensor(request.data, dtype=torch.float32).view(-1, 256)
        with torch.no_grad():
            recon = vae_model(x)  # shape: (N, 256)
        recon_error = torch.mean((x - recon) ** 2).item()
        is_fraud = recon_error > 0.1  # threshold (tweak)
        return FraudDetectResponse(fraud_detected=is_fraud, error=float(recon_error))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fraud detection failed: {str(e)}")

# 3) Dispute Forecasting (GNN)
@app.post("/predict_dispute", response_model=DisputePredictResponse, tags=["Dispute Prediction"])
async def predict_dispute(request: DisputePredictRequest):
    try:
        risk = predict_dispute_graph(request.graph_data)
        return DisputePredictResponse(dispute_risk=risk)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dispute prediction failed: {str(e)}")

# 4) Boundary Validation (ResNet-50 placeholder)
@app.post("/validate_boundary", response_model=BoundaryValidateResponse, tags=["Boundary Validation"])
async def validate_boundary(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        # Placeholder: pretend we ran a ResNet and found no overlaps
        valid = True
        overlaps = []  # would be a list of overlap regions if detected
        return BoundaryValidateResponse(valid=valid, overlaps=overlaps)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Boundary validation failed: {str(e)}")

# 5) Tax Prediction (LSTM)
@app.post("/predict_tax", response_model=TaxPredictResponse, tags=["Tax Prediction"])
async def predict_tax(request: TaxPredictRequest):
    try:
        seq = np.array(request.history, dtype=float)
        # Lightweight placeholder: simple moving average trend
        if len(seq) < 3:
            risk = 0.1
        else:
            trend = float(seq[-1] - seq[0])
            risk = min(max(trend / max(abs(trend), 1e-6) * 0.1 + 0.2, 0.0), 0.95)
        return TaxPredictResponse(evasion_risk=float(risk))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tax prediction failed: {str(e)}")

# 6) Dispute Resolution (DQN)
@app.post("/resolve_dispute", response_model=DisputeResolveResponse, tags=["Dispute Resolution"])
async def resolve_dispute(request: DisputeResolveRequest):
    try:
        # Mock policy: pick from a small set
        actions = ["Recommend Mediation", "Refer to Legal Dept.", "Initiate Arbitration", "Close Case"]
        action = actions[0]
        return DisputeResolveResponse(action=action)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dispute resolution failed: {str(e)}")

# 7) Ownership Verification (real-time stub)
@app.get("/verify_ownership/{id}", tags=["Ownership Verification"])
async def verify_ownership(id: str):
    # Placeholder: simulate lookup
    return {"verified": True, "id": id, "details": {"owner": "John Doe", "plot_id": "PLOT-001"}}

# 8) Wav2Vec Bengali ASR (mock)
@app.post("/asr_bn", response_model=ASRResponse, tags=["Speech & Voice"])
async def asr_bn(file: UploadFile = File(...)):
    # In production, you would stream audio to a Wav2Vec model
    # Here we return a dummy transcription
    _ = await file.read()
    return ASRResponse(text="এই ডিড নথি যাচাই করার জন্য ডেমো ট্রান্সক্রিপশন।")

# 9) GAN-based Synthetic Data (mock)cd 
@app.post("/generate_synthetic_data", response_model=GANSyntheticResponse, tags=["Data Synthesis"])
async def generate_synthetic_data(req: GANSyntheticRequest):
    count = max(1, req.count)
    samples = []
    for i in range(count):
        samples.append({"id": f"synthetic-{i}", "features": [0.0, 0.1, 0.2]})
    return GANSyntheticResponse(samples=samples)

# 10) Fairness / Adversarial Debiasing (mock)
@app.post("/assess_fairness", response_model=FairnessResponse, tags=["Fairness"])
async def assess_fairness(req: FairnessRequest):
    # Placeholder bias score
    score = 0.05  # lower is better
    return FairnessResponse(bias_score=score)

# Root
@app.get("/", tags=["Root"])
async def root():
    return {"message": "DeedAI-EG Backend is running. Endpoints: /parse_deed, /detect_fraud, /predict_dispute, /validate_boundary, /predict_tax, /resolve_dispute, /verify_ownership/{id}, /asr_bn, /generate_synthetic_data, /assess_fairness"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
