import secrets
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.concurrency import run_in_threadpool


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
load_dotenv(PROJECT_DIR / ".env")

RAG_DIR = PROJECT_DIR / "Day13Lab"
sys.path.insert(0, str(RAG_DIR))
from rag_v2 import answer_question  # noqa: E402


app = FastAPI(title="Helpdesk RAG API", version="1.0.0")

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(api_key: str | None = Security(api_key_header)):
    expected_key = __import__("os").getenv("API_AUTH_TOKEN")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured.",
        )

    if not api_key or not secrets.compare_digest(api_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    return api_key


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class AskResponse(BaseModel):
    answer: str
    context: str
    latency: float
    retrieved_chunks: list[Any]


class HealthResponse(BaseModel):
    status: str


@app.get("/health", response_model=HealthResponse)
async def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
@limiter.limit("10/minute")
async def ask(
    request: Request,
    body: AskRequest,
    k: int = Query(default=3, ge=1, le=10),
    _api_key: str = Depends(require_api_key),
):
    result = await run_in_threadpool(answer_question, body.question, k)

    return {
        "answer": result["answer"],
        "context": result.get("context", ""),
        "latency": float(result.get("latency", 0.0)),
        "retrieved_chunks": result.get("retrieved_chunks", []),
    }