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

## Deploy a demo

This deployment is suitable only for a personal demo with non-sensitive documents:

- The API has no authentication, so anyone who can reach its URL can send requests and use the configured Gemini quota. CORS is not authentication.
- Documents and embeddings are kept in process memory and are lost when the service restarts or redeploys.
- Do not upload confidential documents or expose a Gemini key in the frontend.

### 1. Deploy the FastAPI backend to Render

Create a Render Web Service from this GitHub repository. Use the repository root as the service root and configure:

```text
Build command: pip install -r backend/requirements.txt
Start command: uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

Add this environment variable in the backend Web Service's Render settings:

```text
GEMINI_API_KEY=<your Gemini API key>
```

Keep the Gemini key in this backend service only. Verify the backend at `https://<your-render-backend>.onrender.com/api/health`.

### 2. Deploy the React frontend to Render

Create a Render Static Site from the same GitHub repository and branch. Use the repository root as the service root and configure:

```text
Build command: npm run build
Publish directory: dist
```

Set this environment variable in the static site's Render settings before its first deploy:

```text
VITE_API_BASE_URL=https://<your-render-backend>.onrender.com
```

Render installs the frontend dependencies during the static-site build. Deploy the site and copy its exact HTTPS origin, for example `https://your-frontend.onrender.com`.

### 3. Allow the frontend to call the backend

In the backend Web Service's Render environment settings, add:

```text
FRONTEND_ORIGINS=https://your-frontend.onrender.com
```

Use your actual static-site origin, with no path or trailing slash. If you add a custom frontend domain, include it as another comma-separated origin. Save the setting and let the backend redeploy. The frontend and backend are separate services with different URLs, so this CORS setting is still needed even though both are hosted by Render.

`VITE_API_BASE_URL` is included in the browser build, so it must contain only the backend URL—not secrets. Keep `GEMINI_API_KEY` only in the backend Web Service's environment settings.

## Checks

```powershell
npm run lint
npm run build
backend\venv\Scripts\python.exe -m unittest backend.test_regressions -v
```

To preview the production UI bundle, run `npm run build` followed by `npm run preview`. Vite preview is for local verification. The backend currently keeps documents in memory, so a restart clears them.

Gemini quota and billing depend on the configured Google project; the model names alone do not guarantee free-tier access.

## Author

Rohit Gupta
