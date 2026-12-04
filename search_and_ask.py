import json
import os
import re
import time
from datetime import datetime
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

# 1. Load your secret API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("ERROR: GEMINI_API_KEY not found in .env")
    exit()

# Fail fast: 30-second timeout and no hidden multi-minute SDK waits
client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=30 * 1000,
        retry_options=types.HttpRetryOptions(attempts=1),
    ),
)

ANSWER_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]
EMBED_MODEL = "gemini-embedding-001"
INDEX_FILE = "notes_index.json"
LOG_FILE = "query_logs.jsonl"


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def get_query_embedding(query_text):
    for attempt in range(4):
        try:
            res = client.models.embed_content(
                model=EMBED_MODEL,
                contents=query_text,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
            )
            return np.array(res.embeddings[0].values, dtype=np.float32)
        except Exception as e:
            err_info = f"{type(e).__name__}: {e}"
            if any(w in err_info for w in ["429", "503", "UNAVAILABLE", "10054", "ConnectError", "Timeout", "RemoteProtocolError"]):
                wait_sec = 4 * (attempt + 1)
                print(f"  Temporary hiccup getting search numbers. Retrying in {wait_sec}s...")
                time.sleep(wait_sec)
            else:
                raise e
    raise RuntimeError("Could not embed question after retries.")


def generate_with_fallback(prompt, temperature=0.2, json_mode=False):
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
            except Exception as e:
                short_err = f"{type(e).__name__}: {str(e)[:75]}"
                print(f"  {model_name} busy/format issue ({short_err}). Switching immediately...")
                continue
        print("  All models briefly busy. Waiting 10s before retrying...")
        time.sleep(10)
    raise RuntimeError("All answer models are currently busy. Try again in a minute.")


# Pre-Search Query Expansion: Translates hint-free exam clues into textbook keywords
def expand_query(question):
    prompt = f"""
Convert this university exam question into 6 to 10 concise textbook technical keywords/synonyms to help search course notes.
Output ONLY a single comma-separated line of keywords (no explanations).

Question: {question}
"""
    try:
        keywords, _ = generate_with_fallback(prompt, temperature=0.1, json_mode=False)
        keywords = keywords.replace("\n", " ").strip()
        return f"{question} {keywords}", keywords
    except Exception:
        return question, ""


def check_page_citations(answer_text, valid_pages):
    valid_set = set(valid_pages)
    match = re.search(r"###\s*Source Pages(.*)", answer_text, flags=re.IGNORECASE | re.DOTALL)
    section = match.group(1) if match else answer_text
    cited = {int(num) for num in re.findall(r"\bPage\s+(\d+)\b", section, flags=re.IGNORECASE)}
    return sorted(cited - valid_set)


# Stage 1: 13-Mark Exam Writer
def write_exam_draft(question, context_text, picked_pages):
    prompt = f"""
You are a strict Anna University 13-mark exam writer for a B.Tech AI student.

STUDENT QUESTION:
{question}

RETRIEVED NOTES EXCERPTS (Allowed Source Pages: {picked_pages}):
{context_text}

STRICT RULES:
1. NO greetings, NO intro chat. Start immediately with "### Simple Definition".
2. Use ONLY facts, formulas, examples, and concepts explicitly present in the Retrieved Notes Excerpts above.
3. If the excerpts do not contain enough information to answer the question, output ONLY:
   "This topic does not appear to be covered in the retrieved pages of your uploaded notes."
4. COMPLETENESS RULE: If the excerpts list multiple types, properties, components, or steps (e.g., all 5 agent types or all 7 environment classifications), enumerate EVERY SINGLE ONE present in the excerpts with its example.
5. NUMERICAL / EXAMPLE RULE: If the excerpts contain a graph, search tree, edge costs, or worked example, show the step-by-step node expansion order, cumulative path costs, final optimal path, and total cost calculation clearly.
6. DIAGRAM RULE: Always include a clean ASCII box-and-arrow diagram inside a ```text code block whenever the topic involves an architecture, agent loop, search tree, or workflow, using ONLY labels from the excerpts.
7. Use these exact Markdown headings:
   ### Simple Definition
   ### Detailed Exam Explanation
   ### Diagram / Worked Illustration  (include whenever relevant)
   ### Key Points to Remember
   ### Source Pages  (list ONLY exact page numbers from {picked_pages} that you used, as "- Page X: ...")
"""
    return generate_with_fallback(prompt, temperature=0.2, json_mode=False)


# Stage 2: Independent JSON Fact-Checker
def verify_draft_claims(question, draft_answer, context_text, picked_pages):
    prompt = f"""
You are a strict fact-checking auditor for a university RAG system.
Compare the DRAFT ANSWER against ONLY the RETRIEVED NOTES EXCERPTS.

STUDENT QUESTION: {question}
ALLOWED RETRIEVED PAGES: {picked_pages}

RETRIEVED NOTES EXCERPTS:
{context_text}

DRAFT ANSWER TO AUDIT:
{draft_answer}

Return ONLY valid JSON:
{{
  "status": "VERIFIED" or "NEEDS_HEAL",
  "total_claims": <integer>,
  "grounded_claims": <integer>,
  "unsupported_claims": [
    {{"claim": "exact unsupported sentence or phrase", "reason": "why it is not in the excerpts"}}
  ],
  "citation_issues": [
    "describe any wrong or hallucinated page citation, or leave empty list"
  ]
}}
Set "status" to "NEEDS_HEAL" if unsupported_claims OR citation_issues is non-empty. Otherwise set "status" to "VERIFIED".
"""
    audit, used_model = generate_with_fallback(prompt, temperature=0.1, json_mode=True)

    unsupported = audit.get("unsupported_claims", [])
    if not isinstance(unsupported, list):
        unsupported = []
    citation_issues = audit.get("citation_issues", [])
    if not isinstance(citation_issues, list):
        citation_issues = []

    invalid_pages = check_page_citations(draft_answer, picked_pages)
    for bad_p in invalid_pages:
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


# Stage 3: Targeted Self-Healing Rewriter
def heal_answer(question, draft_answer, context_text, audit_report, picked_pages):
    issues_json = json.dumps(
        {
            "unsupported_claims": audit_report["unsupported_claims"],
            "citation_issues": audit_report["citation_issues"],
        },
        indent=2,
    )
    prompt = f"""
You are a precision fact-healing editor. Fix ONLY the flagged issues in the DRAFT ANSWER using ONLY the RETRIEVED NOTES EXCERPTS.

STUDENT QUESTION: {question}
ALLOWED SOURCE PAGES: {picked_pages}

RETRIEVED NOTES EXCERPTS:
{context_text}

DRAFT ANSWER:
{draft_answer}

AUDIT ISSUES TO FIX:
{issues_json}

REPAIR RULES:
1. Remove or rewrite every unsupported claim listed above so every remaining statement is grounded in the excerpts.
2. Fix any wrong page citations so ONLY pages from {picked_pages} are cited.
3. Keep all verified sections, worked examples, and ASCII ```text diagrams intact.
4. Start directly with "### Simple Definition" (no preamble, no mention of the audit).
"""
    return generate_with_fallback(prompt, temperature=0.1, json_mode=False)


def log_query_run(record):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# 2. Load the saved index
if not os.path.exists(INDEX_FILE):
    print(f"ERROR: {INDEX_FILE} not found. Run index_notes.py first!")
    exit()

with open(INDEX_FILE, "r", encoding="utf-8") as f:
    index_data = json.load(f)

if not index_data:
    print("ERROR: notes_index.json is empty.")
    exit()

# Group chunks by page for fast Page-Aware Neighbor Expansion
chunks_by_page = {}
for item in index_data:
    chunks_by_page.setdefault(item["page"], []).append(item)

# 3. Prepare BM25 + Normalized Vector Matrix
tokenized_chunks = [tokenize(item["text"]) for item in index_data]
bm25 = BM25Okapi(tokenized_chunks)

embeddings = np.array([item["embedding"] for item in index_data], dtype=np.float32)
norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
norm_embeddings = embeddings / norms

pages_count = len(chunks_by_page)
print("QueryGuard Ready (13-Mark Mode + Page-Aware Retrieval + Self-Healing Guard)")
print(f"Loaded {len(index_data)} searchable chunks across {pages_count} pages.")
print("Tip: Ask ONE question at a time for best accuracy. Type 'exit' to quit.\n")


# 4. Hybrid Search (BM25 + Semantic RRF) + Page-Aware Neighbor Expansion
def hybrid_search_with_neighbors(search_query, top_k=6, max_chunks=12):
    bm25_scores = bm25.get_scores(tokenize(search_query))

    q_vec = get_query_embedding(search_query)
    q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-10)
    vector_scores = norm_embeddings @ q_vec

    bm25_order = np.argsort(bm25_scores)[::-1]
    vec_order = np.argsort(vector_scores)[::-1]

    rrf_scores = {}
    for rank, idx in enumerate(bm25_order):
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)
    for rank, idx in enumerate(vec_order):
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)

    top_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    # Collect unique pages in rank order, then include ALL chunks on the top pages
    ranked_pages = []
    for idx in top_indices:
        p = index_data[idx]["page"]
        if p not in ranked_pages:
            ranked_pages.append(p)

    expanded = []
    seen_ids = set()
    for p in ranked_pages:
        for chunk in chunks_by_page[p]:
            if chunk["id"] not in seen_ids and len(expanded) < max_chunks:
                expanded.append(chunk)
                seen_ids.add(chunk["id"])

    # Keep chunks ordered cleanly by page number for the writer
    expanded.sort(key=lambda c: (c["page"], c["id"]))
    return expanded


# 5. Interactive Loop
try:
    while True:
        question = input("\nAsk ONE question from your 30-page notes: ").strip()
        if not question:
            continue
        if question.lower() in ["exit", "quit"]:
            print("Goodbye! Happy studying.")
            break

        total_start = time.time()

        # --- EXPAND & RETRIEVE ---
        t0 = time.time()
        print("1/3 Expanding query & searching notes (Hybrid RRF + Page-Aware Expansion)...")
        expanded_query, extra_terms = expand_query(question)
        if extra_terms:
            print(f"    Expanded terms: {extra_terms}")
        top_chunks = hybrid_search_with_neighbors(expanded_query, top_k=6, max_chunks=12)
        search_sec = round(time.time() - t0, 2)

        picked_pages = sorted({c["page"] for c in top_chunks})
        print(f"    Loaded {len(top_chunks)} chunks across Page(s): {picked_pages} ({search_sec}s)")

        context_text = "\n\n".join(
            [f"[Page {c['page']} | Chunk {c['id']}]\n{c['text']}" for c in top_chunks]
        )

        # --- WRITE DRAFT ---
        t1 = time.time()
        print("2/3 Drafting 13-mark exam answer...")
        draft_answer, writer_model = write_exam_draft(question, context_text, picked_pages)
        write_sec = round(time.time() - t1, 2)

        if "does not appear to be covered in the retrieved pages" in draft_answer.lower():
            total_sec = round(time.time() - total_start, 2)
            print(f"\n--- QueryGuard Answer ({writer_model} | {total_sec}s) ---\n")
            print(draft_answer)
            print("\n--- Trust Report ---")
            print(f"Status  : ABSTAINED (Topic not found in pages {picked_pages})")
            print(f"Timings : Search {search_sec}s | Write {write_sec}s | Total {total_sec}s")
            print("=" * 60)
            continue

        # --- AUDIT CLAIMS ---
        t2 = time.time()
        print("3/3 Running Self-Healing Fact-Checker...")
        audit_report, checker_model = verify_draft_claims(question, draft_answer, context_text, picked_pages)
        verify_sec = round(time.time() - t2, 2)

        # --- SELF-HEAL (ONLY IF NEEDED) ---
        heal_sec = 0.0
        healer_model = None
        final_answer = draft_answer
        final_status = "VERIFIED"

        if audit_report["status"] == "NEEDS_HEAL":
            issue_count = len(audit_report["unsupported_claims"]) + len(audit_report["citation_issues"])
            print(f"    [!] Auditor caught {issue_count} issue(s). Self-healing answer...")
            t3 = time.time()
            final_answer, healer_model = heal_answer(
                question, draft_answer, context_text, audit_report, picked_pages
            )
            heal_sec = round(time.time() - t3, 2)
            final_status = "HEALED"

        total_sec = round(time.time() - total_start, 2)

        print(f"\n--- Verified 13-Mark Answer ({total_sec}s) ---\n")
        print(final_answer)

        print("\n--- QueryGuard Trust Report ---")
        print(f"Status        : {final_status}")
        if audit_report["total_claims"] > 0:
            print(f"Draft Audit   : {audit_report['grounded_claims']}/{audit_report['total_claims']} claims supported on first pass")
        if final_status == "HEALED":
            print("Issues Healed :")
            for item in audit_report["unsupported_claims"]:
                print(f"  - Fixed claim: {item.get('claim', '')[:100]} ({item.get('reason', '')})")
            for cit in audit_report["citation_issues"]:
                print(f"  - Fixed citation: {cit}")
        models_used = f"Writer={writer_model}, Auditor={checker_model}"
        if healer_model:
            models_used += f", Healer={healer_model}"
        print(f"Models Used   : {models_used}")
        print(f"Latency Split : Search {search_sec}s | Write {write_sec}s | Audit {verify_sec}s | Heal {heal_sec}s | Total {total_sec}s")
        print("=" * 60)

        log_query_run({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "question": question,
            "expanded_terms": extra_terms,
            "pages": picked_pages,
            "chunks_used": len(top_chunks),
            "status": final_status,
            "grounded_claims": audit_report["grounded_claims"],
            "total_claims": audit_report["total_claims"],
            "latency_sec": {
                "search": search_sec,
                "write": write_sec,
                "audit": verify_sec,
                "heal": heal_sec,
                "total": total_sec,
            },
        })
finally:
    client.close()