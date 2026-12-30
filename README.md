# Multimodal RAG Personal Knowledge Assistant

A React and Python/FastAPI Personal Knowledge Assistant that answers questions from uploaded PDF and TXT documents using Retrieval-Augmented Generation (RAG).

## Features

- PDF page-by-page extraction and TXT extraction (UTF-8 / Latin-1 fallback)
- Recursive character splitting (500 characters with 100-character overlap)
- BM25 keyword search, Gemini vector search, and hybrid Reciprocal Rank Fusion (RRF)
- Direct chat and document-grounded chat with source/page references
- React UI served by Vite; FastAPI owns the application API

## Architecture

```text
React UI (Vite :3000) ── CORS/API ──> FastAPI (:8000)
                                        ├── PDF/TXT extraction and chunking
                                        ├── In-memory document and vector storage
                                        └── Gemini text and embedding API
```

The TypeScript/Express API was removed after the UI was verified against FastAPI. `node_modules` remains necessary for React, TypeScript, and Vite; it no longer contains the old API's direct dependencies.

## Run locally

### 1. Set up FastAPI

From the repository root, in PowerShell:

```powershell
python -m venv backend\venv
backend\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

Add your Gemini API key to `backend\.env`. Keep it out of `VITE_` variables because those are exposed to the browser.

Start the API in its own terminal:

```powershell
backend\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 2. Run the React UI

In another terminal:

```powershell
npm install
npm run dev
```

The UI connects to `http://127.0.0.1:8000` by default. To use another API address, set `VITE_API_BASE_URL` in the root `.env` file. Local CORS is restricted to the UI on port 3000.

## Checks

```powershell
npm run lint
npm run build
backend\venv\Scripts\python.exe -m unittest backend.test_regressions -v
```

To preview the production UI bundle, run `npm run build` followed by `npm run preview`. Vite preview is for local verification; production hosting and production CORS origins still need configuration. The backend currently keeps documents in memory, so a restart clears them.

Gemini quota and billing depend on the configured Google project; the model names alone do not guarantee free-tier access.

## Author

Rohit Gupta
