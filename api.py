import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from threading import Lock
from typing import Literal

import numpy as np
import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in .env or server environment variables.")

VISION_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]
ANSWER_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]
EMBED_MODEL = "gemini-embedding-001"
INDEX_FILE = "notes_index.json"
LOG_FILE = "query_logs.jsonl"
PAGES_PER_BATCH = 3
MAX_WORKERS = 3

app = FastAPI(title="QueryGuard Study API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchState:
    def __init__(self):
        self.lock = Lock()
        self.index_data = []
        self.chunks_by_page = {}
        self.bm25 = None
        self.norm_embeddings = None
        self.source_name = "Preloaded Demo Notebook (notes_index.json)"

    def load_from_list(self, data, source_name=None):
        with self.lock:
            self.index_data = data
            if source_name:
                self.source_name = source_name

            self.chunks_by_page = {}
            for item in data:
                self.chunks_by_page.setdefault(item["page"], []).append(item)

            if data:
                tokenized = [tokenize(item["text"]) for item in data]
                self.bm25 = BM25Okapi(tokenized)
                emb = np.array([item["embedding"] for item in data], dtype=np.float32)
                norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10
                self.norm_embeddings = emb / norms
            else:
                self.bm25 = None
                self.norm_embeddings = None


state = SearchState()


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


def make_client(timeout_sec: int = 30):
    return genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(
            timeout=timeout_sec * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def split_into_chunks(text: str, chunk_size: int = 800, overlap: int = 150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += chunk_size - overlap
    return chunks


def save_index_safely(index_data):
    def sort_key(item):
        page_num = int(item.get("page", 0))
        m = re.search(r"_c(\d+)$", str(item.get("id", "")))
        return (page_num, int(m.group(1)) if m else 0)

    index_data.sort(key=sort_key)
    temp_file = f"{INDEX_FILE}.tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(index_data, f)
    os.replace(temp_file, INDEX_FILE)


def embed_texts(client, texts, task_type="RETRIEVAL_DOCUMENT"):
    for attempt in range(4):
        try:
            return client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
        except Exception as e:
            err_info = f"{type(e).__name__}: {e}"
            if any(w in err_info for w in ["429", "503", "UNAVAILABLE", "10054", "ConnectError", "Timeout", "RemoteProtocolError"]):
                time.sleep(4 * (attempt + 1))
            else:
                raise e
    raise RuntimeError("Embedding failed after retries.")


def generate_with_fallback(client, prompt: str, temperature: float = 0.2, json_mode: bool = False):
    config_kwargs = {"temperature": temperature}
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"
    config = types.GenerateContentConfig(**config_kwargs)

    for _round in range(2):
        for model_name in ANSWER_MODELS:
            try:
                res = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                text = (res.text or "").strip()
                if not text:
                    raise ValueError("Empty response received")
                if json_mode:
                    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
                    return json.loads(cleaned), model_name
                return text, model_name
            except Exception:
                continue
        time.sleep(8)
    raise RuntimeError("All Gemini models are currently busy. Please retry in a minute.")


def read_pdf_batch_with_fallback(client, pdf_bytes: bytes, batch_pages: list[int]):
    prompt = (
        f"This attached PDF contains exactly {len(batch_pages)} study-note pages, "
        f"corresponding in exact order to original page numbers {batch_pages}. "
        "Read all text, headings, formulas, and diagram labels accurately from each page. "
        'Return ONLY valid JSON in this exact format: '
        f'{{"pages": [{{"page": {batch_pages[0]}, "text": "..."}}, ...]}} '
        "using the exact original page numbers listed above."
    )

    for _round in range(2):
        for model_name in VISION_MODELS:
            try:
                res = client.models.generate_content(
                    model=model_name,
                    contents=[
                        prompt,
                        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                    ],
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                raw = (res.text or "").strip()
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
                parsed = json.loads(raw)
                pages_list = parsed.get("pages", []) if isinstance(parsed, dict) else parsed
                valid_entries = [item for item in pages_list if isinstance(item, dict)]
                if not valid_entries:
                    raise ValueError("Empty JSON page list")

                returned_nums = [int(item.get("page", -1)) for item in valid_entries]
                if set(returned_nums) != set(batch_pages) and len(valid_entries) == len(batch_pages):
                    for item, true_num in zip(valid_entries, batch_pages):
                        item["page"] = true_num

                return valid_entries
            except Exception:
                continue
        time.sleep(10)
    raise RuntimeError(f"Failed to read scanned pages {batch_pages}.")


def process_scanned_batch(batch_pages: list[int], pdf_bytes: bytes):
    client = make_client(timeout_sec=90)
    try:
        pages_list = read_pdf_batch_with_fallback(client, pdf_bytes, batch_pages)
        batch_meta, batch_texts, seen = [], [], set()
        for entry in pages_list:
            p_num = int(entry.get("page", -1))
            p_text = str(entry.get("text", "")).strip()
            if p_num not in batch_pages or p_num in seen or not p_text:
                continue
            seen.add(p_num)
            for idx, chunk in enumerate(split_into_chunks(p_text)):
                batch_meta.append((p_num, idx + 1, chunk))
                batch_texts.append(chunk)

        if not batch_texts:
            return []

        emb_res = embed_texts(client, batch_texts, task_type="RETRIEVAL_DOCUMENT")
        return [
            {"id": f"p{p_num}_c{c_idx}", "page": p_num, "text": chunk, "embedding": emb.values}
            for (p_num, c_idx, chunk), emb in zip(batch_meta, emb_res.embeddings)
        ]
    finally:
        client.close()


def expand_query(client, question: str, problem_input: str = "", mode: str = "exam_notes"):
    combined_context = f"{question} {problem_input}".strip()
    mode_hint = {
        "exam_notes": "university exam theory and definitions",
        "solve_numerical": "algorithm rules, step cost, path cost, traversal order, complexity",
        "apply_concept": "framework, classification properties, PEAS, agent types, rules",
    }.get(mode, "university exam theory")

    prompt = (
        f"Convert this study query ({mode_hint}) into 6 to 10 concise textbook technical keywords/synonyms "
        "to search course notes. Output ONLY a single comma-separated line of keywords.\n\n"
        f"Query: {combined_context}"
    )
    try:
        keywords, _ = generate_with_fallback(client, prompt, temperature=0.1, json_mode=False)
        keywords = keywords.replace("\n", " ").strip()
        return f"{combined_context} {keywords}", keywords
    except Exception:
        return combined_context, ""


def hybrid_search_with_neighbors(client, search_query: str, top_k: int = 6, max_chunks: int = 12):
    with state.lock:
        if not state.index_data or state.bm25 is None or state.norm_embeddings is None:
            raise HTTPException(status_code=400, detail="No notes indexed yet. Please upload a PDF first.")
        bm25_scores = state.bm25.get_scores(tokenize(search_query))
        norm_emb = state.norm_embeddings
        index_snapshot = state.index_data
        pages_map = state.chunks_by_page

    q_res = embed_texts(client, search_query, task_type="RETRIEVAL_QUERY")
    q_vec = np.array(q_res.embeddings[0].values, dtype=np.float32)
    q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-10)
    vector_scores = norm_emb @ q_vec

    bm25_order = np.argsort(bm25_scores)[::-1]
    vec_order = np.argsort(vector_scores)[::-1]

    rrf_scores = {}
    for rank, idx in enumerate(bm25_order):
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)
    for rank, idx in enumerate(vec_order):
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)

    top_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    ranked_pages = []
    for idx in top_indices:
        p = index_snapshot[idx]["page"]
        if p not in ranked_pages:
            ranked_pages.append(p)

    expanded, seen_ids = [], set()
    for p in ranked_pages:
        for chunk in pages_map[p]:
            if chunk["id"] not in seen_ids and len(expanded) < max_chunks:
                expanded.append(chunk)
                seen_ids.add(chunk["id"])

    expanded.sort(key=lambda c: (c["page"], c["id"]))
    return expanded


def check_page_citations(answer_text: str, valid_pages: list[int]):
    valid_set = set(valid_pages)
    match = re.search(r"###\s*Source Pages(.*)", answer_text, flags=re.IGNORECASE | re.DOTALL)
    section = match.group(1) if match else answer_text
    cited = {int(num) for num in re.findall(r"\bPage\s+(\d+)\b", section, flags=re.IGNORECASE)}
    return sorted(cited - valid_set)


def write_exam_draft(
    client,
    question: str,
    context_text: str,
    picked_pages: list[int],
    marks: int,
    mode: str = "exam_notes",
    problem_input: str = "",
):
    if marks == 2:
        marks_guidance = (
            "STRICT LENGTH: 40 to 70 words maximum. Do NOT exceed 70 words.\n"
            "ALLOWED HEADINGS ONLY (in this exact order):\n"
            "### Simple Definition  (2 crisp sentences + 2 short bullet points)\n"
            f"### Source Pages  (list ONLY exact page numbers from {picked_pages} used, as \"- Page X\")\n"
            "FORBIDDEN: Do NOT include 'Detailed Exam Explanation', 'Key Points to Remember', long examples, or diagrams."
        )
    elif marks == 5:
        diagram_note = (
            "Include a brief diagram or step table ONLY because mode is solve_numerical."
            if mode == "solve_numerical"
            else "Do NOT include any Mermaid diagram or ASCII diagram."
        )
        marks_guidance = (
            "STRICT LENGTH: 130 to 200 words maximum. Do NOT exceed 200 words.\n"
            "ALLOWED HEADINGS ONLY (in this exact order):\n"
            "### Simple Definition  (2 concise sentences)\n"
            "### Key Explanation  (4-5 concise bullet points + 1 brief example from notes if relevant)\n"
            f"### Source Pages  (list ONLY exact page numbers from {picked_pages} used, as \"- Page X\")\n"
            f"DIAGRAM RULE: {diagram_note}"
        )
    elif marks == 8:
        marks_guidance = (
            "TARGET LENGTH: 250 to 350 words.\n"
            "REQUIRED HEADINGS (in this exact order):\n"
            "### Simple Definition\n"
            "### Detailed Explanation\n"
            "### Worked Example / Diagram  (include a brief worked example or clean ```mermaid diagram using simple alphanumeric IDs like A[\"Start\"] when helpful)\n"
            f"### Source Pages  (list ONLY exact page numbers from {picked_pages} used, as \"- Page X\")"
        )
    else:
        marks_guidance = (
            "TARGET LENGTH: 450 to 650 words (comprehensive university exam answer).\n"
            "REQUIRED HEADINGS (in this exact order):\n"
            "### Simple Definition\n"
            "### Detailed Exam Explanation\n"
            "### Worked Solution / Diagram  (include a step-by-step worked example/calculation and a clean ```mermaid flowchart/graph using simple alphanumeric node IDs like A, B, C and quoted labels like A[\"Start: S\"])\n"
            "### Key Points to Remember\n"
            f"### Source Pages  (list ONLY exact page numbers from {picked_pages} used, as \"- Page X\")"
        )

    mode_instructions = {
        "exam_notes": (
            "Use ONLY facts, formulas, and concepts present in the Retrieved Notes Excerpts. "
            "If an example is asked for and not in the excerpts, add a brief clearly labeled '(Illustrative Exam Example)'."
        ),
        "solve_numerical": (
            "Solve the numerical/graph/search/cost problem step-by-step using ONLY the algorithm rules, formulas, "
            "and definitions from the Retrieved Notes Excerpts applied to the given problem numbers/edges/states. "
            "Show step-by-step expansion or calculation clearly, verify arithmetic carefully, and state the final answer."
        ),
        "apply_concept": (
            "Apply the definitions, properties, and frameworks from the Retrieved Notes Excerpts to the target scenario/problem. "
            "Clearly separate 'From Notes (Concept/Rule)' from 'Applied to Given Scenario' so the grounding boundary is transparent."
        ),
    }[mode]

    problem_block = f"\nGIVEN NUMERICAL / SCENARIO INPUT:\n{problem_input.strip()}\n" if problem_input.strip() else ""

    prompt = f"""
You are a strict university exam assistant for a B.Tech student.
TARGET DEPTH ({marks} MARKS):
{marks_guidance}

MODE ({mode}): {mode_instructions}

STUDENT QUESTION:
{question}
{problem_block}
RETRIEVED NOTES EXCERPTS (Allowed Source Pages: {picked_pages}):
{context_text}

STRICT RULES:
1. NO greetings or filler intros. Start immediately with "### Simple Definition".
2. Strictly obey the word count ceiling and allowed headings for {marks} MARKS above.
3. If the core concept/algorithm/framework required by the question is completely absent from the Retrieved Notes Excerpts, output ONLY:
   "This topic does not appear to be covered in the retrieved pages of your uploaded notes."
"""
    return generate_with_fallback(client, prompt, temperature=0.15, json_mode=False)


def verify_draft_claims(
    client,
    question: str,
    draft_answer: str,
    context_text: str,
    picked_pages: list[int],
    mode: str = "exam_notes",
    problem_input: str = "",
):
    allow_note = ""
    if mode in ("solve_numerical", "apply_concept"):
        allow_note = (
            "- For 'solve_numerical' or 'apply_concept' mode: numbers, nodes, edges, or scenario details given by the user "
            "or explicitly labeled as an example/application of a note rule are ALLOWED, provided the underlying algorithm/concept/rule "
            "matches the Retrieved Notes Excerpts and arithmetic/logic steps are consistent.\n"
        )

    prompt = f"""
You are a strict fact-checking auditor for a university RAG system.
Audit the DRAFT ANSWER against the RETRIEVED NOTES EXCERPTS (and user-supplied problem/scenario inputs where applicable).

MODE: {mode}
STUDENT QUESTION: {question}
USER PROBLEM/SCENARIO INPUT: {problem_input or "None"}
ALLOWED RETRIEVED PAGES: {picked_pages}

RETRIEVED NOTES EXCERPTS:
{context_text}

DRAFT ANSWER TO AUDIT:
{draft_answer}

RULES:
- Clear paraphrasing of excerpt facts is SUPPORTED.
- Brief examples explicitly labeled "(Illustrative Exam Example)" are SUPPORTED when consistent with the excerpts.
{allow_note}- Flag invented textbook facts, unmentioned formulas/rules, arithmetic errors, or wrong page citations as UNSUPPORTED.

Return ONLY valid JSON:
{{
  "status": "VERIFIED" or "NEEDS_HEAL",
  "total_claims": <integer>,
  "grounded_claims": <integer>,
  "unsupported_claims": [
    {{"claim": "exact unsupported sentence or step", "reason": "why it fails verification"}}
  ],
  "citation_issues": ["describe any wrong page citation, or leave empty list"]
}}
Set "status" to "NEEDS_HEAL" if unsupported_claims OR citation_issues is non-empty. Otherwise set "status" to "VERIFIED".
"""
    audit, used_model = generate_with_fallback(client, prompt, temperature=0.1, json_mode=True)

    unsupported = audit.get("unsupported_claims", [])
    if not isinstance(unsupported, list):
        unsupported = []
    citation_issues = audit.get("citation_issues", [])
    if not isinstance(citation_issues, list):
        citation_issues = []

    for bad_p in check_page_citations(draft_answer, picked_pages):
        citation_issues.append(f"Cited Page {bad_p}, which was not in retrieved pages {picked_pages}.")

    total_claims = int(audit.get("total_claims", 0) or 0)
    grounded_claims = int(audit.get("grounded_claims", total_claims) or 0)
    grounded_claims = min(grounded_claims, total_claims) if total_claims > 0 else 0
    status = "NEEDS_HEAL" if (unsupported or citation_issues or audit.get("status") == "NEEDS_HEAL") else "VERIFIED"

    return {
        "status": status,
        "total_claims": total_claims,
        "grounded_claims": grounded_claims,
        "unsupported_claims": unsupported,
        "citation_issues": citation_issues,
    }, used_model


def heal_answer(
    client,
    question: str,
    draft_answer: str,
    context_text: str,
    audit_report: dict,
    picked_pages: list[int],
    problem_input: str = "",
):
    issues_json = json.dumps(
        {
            "unsupported_claims": audit_report["unsupported_claims"],
            "citation_issues": audit_report["citation_issues"],
        },
        indent=2,
    )
    prompt = f"""
You are a precision fact-healing editor. Fix ONLY the flagged issues in the DRAFT ANSWER using the RETRIEVED NOTES EXCERPTS
and any valid given problem inputs.

STUDENT QUESTION: {question}
GIVEN PROBLEM/SCENARIO INPUT: {problem_input or "None"}
ALLOWED SOURCE PAGES: {picked_pages}

RETRIEVED NOTES EXCERPTS:
{context_text}

DRAFT ANSWER:
{draft_answer}

AUDIT ISSUES TO FIX:
{issues_json}

REPAIR RULES:
1. Fix or remove every flagged claim/calculation/citation issue listed above.
2. Keep valid sections, arithmetic, and ```mermaid diagrams intact (fix Mermaid syntax if broken).
3. Start directly with "### Simple Definition" (no intro chat).
"""
    return generate_with_fallback(client, prompt, temperature=0.1, json_mode=False)


@app.on_event("startup")
def startup_load_index():
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        state.load_from_list(data, source_name="Demo Notebook (sample_notes.pdf)")
        print(f"[QueryGuard] Loaded {len(data)} chunks across {len(state.chunks_by_page)} pages.")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Student exam question or problem prompt")
    problem_input: str = Field(default="", description="Optional numerical graph/edges/values or scenario details")
    marks: Literal[2, 5, 8, 13] = Field(default=5, description="Target exam mark weight")
    mode: Literal["exam_notes", "solve_numerical", "apply_concept"] = Field(
        default="exam_notes",
        description="Answering mode: exam_notes, solve_numerical, or apply_concept",
    )


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "source_name": state.source_name,
        "pages_indexed": len(state.chunks_by_page),
        "chunks_indexed": len(state.index_data),
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    start_time = time.time()
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid PDF file: {e}")

    total_pages = len(doc)
    typed_pages, scanned_pages = [], []
    for idx in range(total_pages):
        p_num = idx + 1
        text = doc[idx].get_text().strip()
        if len(text) >= 30:
            typed_pages.append((p_num, text))
        else:
            scanned_pages.append(p_num)

    scanned_batches = []
    for i in range(0, len(scanned_pages), PAGES_PER_BATCH):
        batch_pages = scanned_pages[i : i + PAGES_PER_BATCH]
        sub_doc = pymupdf.open()
        for p_num in batch_pages:
            sub_doc.insert_pdf(doc, from_page=p_num - 1, to_page=p_num - 1)
        scanned_batches.append((batch_pages, sub_doc.tobytes(garbage=4, deflate=True)))
        sub_doc.close()
    doc.close()

    new_index = []

    if typed_pages:
        meta, texts = [], []
        for p_num, p_text in typed_pages:
            for c_idx, chunk in enumerate(split_into_chunks(p_text)):
                meta.append((p_num, c_idx + 1, chunk))
                texts.append(chunk)
        client = make_client(timeout_sec=45)
        try:
            emb_res = embed_texts(client, texts, task_type="RETRIEVAL_DOCUMENT")
        finally:
            client.close()
        for (p_num, c_idx, chunk), emb in zip(meta, emb_res.embeddings):
            new_index.append({"id": f"p{p_num}_c{c_idx}", "page": p_num, "text": chunk, "embedding": emb.values})

    failed_batches = []
    if scanned_batches:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(process_scanned_batch, bp, b_bytes): bp
                for bp, b_bytes in scanned_batches
            }
            for future in as_completed(futures):
                bp = futures[future]
                try:
                    new_index.extend(future.result())
                except Exception:
                    failed_batches.append(bp)

    if not new_index:
        raise HTTPException(status_code=500, detail="Could not extract readable text from the PDF.")

    save_index_safely(new_index)
    state.load_from_list(new_index, source_name=file.filename)
    elapsed = round(time.time() - start_time, 1)

    return {
        "status": "indexed",
        "filename": file.filename,
        "total_pages": total_pages,
        "pages_indexed": len(state.chunks_by_page),
        "chunks_indexed": len(new_index),
        "failed_batches": failed_batches,
        "elapsed_sec": elapsed,
    }


@app.post("/ask")
def ask_question(req: AskRequest):
    total_start = time.time()
    client = make_client(timeout_sec=30)

    try:
        t0 = time.time()
        expanded_query, extra_terms = expand_query(client, req.question, req.problem_input, req.mode)
        if req.marks == 2:
            top_k, max_chunks = 3, 4
        elif req.marks == 5:
            top_k, max_chunks = 4, 6
        else:
            top_k, max_chunks = 6, 12
        top_chunks = hybrid_search_with_neighbors(client, expanded_query, top_k=top_k, max_chunks=max_chunks)
        search_sec = round(time.time() - t0, 2)

        picked_pages = sorted({c["page"] for c in top_chunks})
        context_text = "\n\n".join(
            [f"[Page {c['page']} | Chunk {c['id']}]\n{c['text']}" for c in top_chunks]
        )

        t1 = time.time()
        draft_answer, writer_model = write_exam_draft(
            client, req.question, context_text, picked_pages, req.marks, req.mode, req.problem_input
        )
        write_sec = round(time.time() - t1, 2)

        if "does not appear to be covered in the retrieved pages" in draft_answer.lower():
            total_sec = round(time.time() - total_start, 2)
            return {
                "answer": draft_answer,
                "marks": req.marks,
                "mode": req.mode,
                "source_pages": picked_pages,
                "expanded_terms": extra_terms,
                "trust_report": {
                    "status": "ABSTAINED",
                    "grounded_claims": 0,
                    "total_claims": 0,
                    "healed_issues": [],
                    "models_used": {"writer": writer_model},
                    "latency_sec": {"search": search_sec, "write": write_sec, "audit": 0.0, "heal": 0.0, "total": total_sec},
                },
            }

        t2 = time.time()
        audit_report, checker_model = verify_draft_claims(
            client, req.question, draft_answer, context_text, picked_pages, req.mode, req.problem_input
        )
        verify_sec = round(time.time() - t2, 2)

        heal_sec = 0.0
        healer_model = None
        final_answer = draft_answer
        final_status = "VERIFIED"

        if audit_report["status"] == "NEEDS_HEAL":
            t3 = time.time()
            final_answer, healer_model = heal_answer(
                client, req.question, draft_answer, context_text, audit_report, picked_pages, req.problem_input
            )
            heal_sec = round(time.time() - t3, 2)
            final_status = "HEALED"

        total_sec = round(time.time() - total_start, 2)

        healed_issues = [
            f"Claim: {item.get('claim', '')} ({item.get('reason', '')})"
            for item in audit_report["unsupported_claims"]
        ] + [f"Citation: {cit}" for cit in audit_report["citation_issues"]]

        models_used = {"writer": writer_model, "auditor": checker_model}
        if healer_model:
            models_used["healer"] = healer_model

        response_payload = {
            "answer": final_answer,
            "marks": req.marks,
            "mode": req.mode,
            "source_pages": picked_pages,
            "expanded_terms": extra_terms,
            "trust_report": {
                "status": final_status,
                "grounded_claims": audit_report["grounded_claims"],
                "total_claims": audit_report["total_claims"],
                "healed_issues": healed_issues,
                "models_used": models_used,
                "latency_sec": {
                    "search": search_sec,
                    "write": write_sec,
                    "audit": verify_sec,
                    "heal": heal_sec,
                    "total": total_sec,
                },
            },
        }

        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "question": req.question,
                        "marks": req.marks,
                        "mode": req.mode,
                        "pages": picked_pages,
                        "status": final_status,
                        "total_sec": total_sec,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        return response_payload
    finally:
        client.close()
