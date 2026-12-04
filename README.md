# QueryGuard — Self-Healing Grounded Study & Exam Copilot

QueryGuard is a grounded RAG study and exam assistant built with FastAPI, Google Gemini, Hybrid Search, and a Self-Healing Fact-Checker. It indexes both typed and scanned/handwritten PDF notes, answers university exam questions (`2`, `8`, or `13` marks) and numerical/application problems, renders Mermaid diagrams and math, and audits every claim against retrieved note pages before returning the final response.

---

## Architecture

1. **Parallel Batched PDF Ingestion (`api.py` / `index_notes.py`)**
   - Splits uploaded PDFs with `pymupdf` into **typed pages** (extracted locally) and **scanned/handwritten pages** (grouped into mini-PDF batches: 3 pages/batch in `api.py`, 2 pages/batch in `index_notes.py`).
   - Runs scanned batches concurrently via `ThreadPoolExecutor` (`MAX_WORKERS = 3`) using Gemini vision fallback (`gemini-3.5-flash-lite` -> `gemini-3.8-flash` -> `gemini-3.6-flash`).
   - Splits page text into overlapping 800-character chunks (150-char overlap), embeds with `gemini-embedding-001`, and atomically writes `notes_index.json`.

2. **Hybrid BM25 + Semantic RRF Search with Page-Aware Neighbor Expansion**
   - Expands the student's question/problem into 6–10 textbook keywords (`expand_query`).
   - Scores all chunks using **BM25** (`rank_bm25`) and **cosine similarity** over normalized embeddings (`numpy`), then merges rankings with **Reciprocal Rank Fusion (RRF)**.
   - Expands the top-ranked chunks to include **neighboring chunks from the same retrieved pages** (`chunks_by_page`) so multi-part definitions, tables, and algorithm steps stay intact.

3. **Self-Healing Fact-Checker Pipeline (`POST /ask`)**
   - **Write**: Drafts a structured exam answer (`exam_notes`, `solve_numerical`, or `apply_concept`) tailored to `2`, `8`, or `13` marks, or abstains (`ABSTAINED`) when the topic is missing from the retrieved excerpts.
   - **Audit**: An independent JSON fact-checker (`verify_draft_claims`) verifies claims against the retrieved excerpts (and user-provided graph/scenario inputs when applicable) and validates page citations (`check_page_citations`).
   - **Heal**: If unsupported claims or invalid citations are found (`NEEDS_HEAL`), a targeted rewriter (`heal_answer`) repairs only the flagged issues and marks the response `HEALED`; otherwise it returns `VERIFIED`.

4. **FastAPI Backend (`api.py`)**
   - `GET /health` — Reports backend status, active notebook name, `pages_indexed`, and `chunks_indexed`.
   - `POST /upload` — Indexes a newly uploaded PDF into memory and `notes_index.json`.
   - `POST /ask` — Returns `{ answer, marks, mode, source_pages, expanded_terms, trust_report }`.

5. **Mermaid & Math Enabled Frontend (`frontend/index.html`)**
   - Zero-build static web workspace with live `/health` status, PDF upload, quick sample presets, `marked` + KaTeX math rendering, horizontally scrollable Mermaid.js diagrams, and a detailed Trust Report panel (status badge, claim grounding ratio, stage-by-stage latency breakdown, query expansion terms, and healed issues).

---

## Local Startup

1. **Create and activate a virtual environment, then install dependencies:**
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure your Gemini API key in `.env`:**
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

3. **Start the FastAPI backend:**
   ```bash
   uvicorn api:app --reload
   ```
   The API will run at `http://127.0.0.1:8000` and automatically load `notes_index.json` if present.

4. **Open the frontend:**
   Serve `frontend/` locally (or open `frontend/index.html` in your browser):
   ```bash
   python -m http.server 5500 --directory frontend
   ```
   Then visit `http://127.0.0.1:5500` and verify the top-right pill shows the indexed pages and chunks.

*(Optional CLI tools)*: Run `python index_notes.py` to batch-index `sample_notes.pdf` from the command line, or `python search_and_ask.py` for interactive terminal Q&A.

---

## Deployment Notes (Render + Vercel)

### Backend on Render (Web Service)
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
- **Environment Variable:** Set `GEMINI_API_KEY` in the Render dashboard.
- **Free-Tier Spin-Down:** Render free-tier web services sleep after ~15 minutes of inactivity; the first request after idle may take 30–60 seconds to cold-start while `notes_index.json` reloads.
- **Ephemeral Disk Behavior:** Render free-tier instances use an ephemeral filesystem. Because `notes_index.json` is committed to the repository (not ignored in `.gitignore`), the preloaded demo notebook is always available on every boot/redeploy. However, PDFs uploaded at runtime via `POST /upload` (and `query_logs.jsonl`) overwrite local disk only for the lifetime of the running container and will reset after a redeploy or spin-down reset.

### Frontend on Vercel (Static Site)
- **Root Directory:** `frontend`
- **Build Command:** *(none — static `index.html`)*
- **Output Directory:** `.`
- After deploying, paste your Render service URL (e.g., `https://your-service.onrender.com`) into the **API** input in the top bar and click **Check** to connect.

