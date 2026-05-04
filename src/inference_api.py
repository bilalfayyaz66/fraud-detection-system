from fastapi import FastAPI
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
import time


app = FastAPI(title="Fraud Detection Inference API")


REQUEST_COUNT = Counter(
    "fraud_api_request_count",
    "Total API request count"
)

PREDICTION_COUNT = Counter(
    "fraud_prediction_count",
    "Total prediction count",
    ["prediction"]
)

REQUEST_LATENCY = Histogram(
    "fraud_api_latency_seconds",
    "API request latency"
)


class TransactionInput(BaseModel):
    transaction_amount: float
    card1: int
    product_code_encoded: float


@app.get("/")
def health_check():
    return {"status": "running"}


@app.post("/predict")
def predict(transaction: TransactionInput):
    start_time = time.time()
    REQUEST_COUNT.inc()

    # Simple placeholder inference logic for assignment.
    # Later this is replaced with actual trained model loading.
    fraud_probability = 0.80 if transaction.transaction_amount > 300 else 0.20
    prediction = 1 if fraud_probability >= 0.50 else 0

    PREDICTION_COUNT.labels(prediction=str(prediction)).inc()
    REQUEST_LATENCY.observe(time.time() - start_time)

    return {
        "fraud_prediction": prediction,
        "fraud_probability": fraud_probability
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)