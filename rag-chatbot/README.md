# RAG Document Chatbot — Live Demo

**Live demo:** https://gopi-1122.github.io/sakurthigopi.github.io/rag-chatbot/

Extractive retrieval-augmented chatbot over a small sample corpus of my own
project facts. Answers cite their `[source]`; when the documents do not
contain an answer, it refuses instead of inventing one.

## What's here
- `index.html` — simplified browser port (TF-IDF retrieval, no LLM call,
  nothing leaves the browser).
- Full Python version (hybrid TF-IDF + hashed embeddings, FastAPI, Docker)
  is maintained locally as a push-ready project; it is not yet in its own
  public repository.

## Verified locally (re-checked 30 Dec 2026)
- Python version: 8/8 unit tests pass.
- Labelled sample-corpus evaluation: recall@3 **24/24**, refusal accuracy
  **6/6** (30 hand-labelled questions — small demo set, not a benchmark).

## Honest scope
Demo system, not hosted production. No LLM is called in the default run.
Sample data contains my own project facts — replace with real documents.
Next: sentence-embedding model + re-evaluation, own public repo.
