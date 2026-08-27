# TDS GA3

Solutions for the GA3 exercises in the Tools in Data Science coursework.

## Exercises

- `Q2.py`: calls the OpenAI Chat Completions API to count prompt tokens.
- `Q4.py`: encodes the supplied image as base64 for inspection.
- `Q7.py`: FastAPI endpoint that returns the three most similar documents using OpenAI embeddings.
- `Q8.py`: FastAPI endpoints for simple function-parameter extraction and embedding-based document similarity.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in your local `.env` before running `Q2.py`, `Q7.py`, or `Q8.py`. The `.env` file is ignored and must never be committed.

Run the APIs with:

```bash
uvicorn Q7:app --reload
uvicorn Q8:app --reload --port 8001
```

These are coursework examples. The APIs currently use permissive CORS and return generic errors; add authentication, request limits, and production error handling before exposing them publicly.
