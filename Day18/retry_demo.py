import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAG_DIR = ROOT_DIR / "Day13Lab"
sys.path.insert(0, str(RAG_DIR))

from rag_v2 import call_llm_with_retry


logging.basicConfig(level=logging.WARNING)
attempts = 0


class Simulated429Error(Exception):
    code = 429


def fake_llm_call():
    global attempts
    attempts += 1
    print(f"Simulated API attempt {attempts}")

    if attempts < 3:
        raise Simulated429Error("Simulated HTTP 429 rate limit")

    return "Success after simulated retries"


if __name__ == "__main__":
    print(call_llm_with_retry(fake_llm_call))