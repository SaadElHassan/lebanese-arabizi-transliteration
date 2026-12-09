
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import transliterate_sentence


app = FastAPI(
    title="Arabizi AI API",
    description="Lebanese Arabizi Transliteration System",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


class TransliterationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=300)


@app.get("/")
def root():
    return {
        "message": "Arabizi AI backend is running"
    }


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "model": "Mock Dictionary",
        "model_loaded": False
    }


@app.post("/api/transliterate")
def transliterate(request: TransliterationRequest):

    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Input cannot be empty"
        )

    start = time.perf_counter()

    output = transliterate_sentence(request.text)

    elapsed = time.perf_counter() - start

    return {
        "input": request.text,
        "output": output,
        "model": "Mock Dictionary",
        "inference_time_ms": round(elapsed * 1000, 2)
    }
