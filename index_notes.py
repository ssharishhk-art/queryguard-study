import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pymupdf
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Load your secret API key
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    print("ERROR: GEMINI_API_KEY not found in .env")
    exit()

# Start with the fastest lite model first; keep others as instant backups
VISION_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]
EMBED_MODEL = "gemini-embedding-001"
PDF_PATH = "sample_notes.pdf"
INDEX_FILE = "notes_index.json"

PAGES_PER_BATCH = 2   # Splits remaining pages into lighter 2-page uploads
MAX_WORKERS = 3       # 3 parallel requests at once on your single API key


# Helper: Create a fail-fast Gemini client (each worker thread gets its own)
def make_client():
    return genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(
            timeout=90 * 1000,  # 90-second timeout (in milliseconds) for heavier uploads
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


# Helper: Slice a page into smaller overlapping chunks
def split_into_chunks(text, chunk_size=800, overlap=150):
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


# Helper: Sort chunks cleanly by page and chunk number, then save safely
def save_index_safely(index_data):
    def sort_key(item):
        page_num = int(item.get("page", 0))
        chunk_match = re.search(r"_c(\d+)$", str(item.get("id", "")))
        chunk_num = int(chunk_match.group(1)) if chunk_match else 0
        return (page_num, chunk_num)

    index_data.sort(key=sort_key)
    temp_file = f"{INDEX_FILE}.tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(index_data, f)
    os.replace(temp_file, INDEX_FILE)


# Helper: Embed a batch of chunk texts with fast retries
def embed_with_retry(client, texts):
    for attempt in range(4):
        try:
            return client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
        except Exception as e:
            err_info = f"{type(e).__name__}: {e}"
            if any(w in err_info for w in ["429", "503", "UNAVAILABLE", "10054", "ConnectError", "Timeout"]):
                wait_sec = 8 * (attempt + 1)
                print(f"    Embedding busy/timeout. Waiting {wait_sec}s...")
                time.sleep(wait_sec)
            else:
                raise e
    raise RuntimeError("Embedding failed after 4 retries.")


# Helper: Read a 2-page mini-PDF with automatic model fallback
def read_pdf_batch_with_fallback(client, pdf_bytes, batch_pages):
    prompt = (
        f"This attached PDF contains exactly {len(batch_pages)} study-note pages, "
        f"corresponding in exact order to original page numbers {batch_pages}. "
        "Read all text, headings, formulas, and diagram labels accurately from each page. "
        'Return ONLY valid JSON in this exact format: '
        f'{{"pages": [{{"page": {batch_pages[0]}, "text": "..."}}, ...]}} '
        "using the exact original page numbers listed above."
    )

    for round_num in range(2):
        for model_name in VISION_MODELS:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        prompt,
                        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    ),
                )
                raw = (response.text or "").strip()
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
                parsed = json.loads(raw)
                pages_list = parsed.get("pages", []) if isinstance(parsed, dict) else parsed

                if not isinstance(pages_list, list) or not pages_list:
                    raise ValueError("Empty JSON page list")

                # Safety fix: if the model numbered pages 1..2 instead of 25..26, map to true numbers
                valid_entries = [item for item in pages_list if isinstance(item, dict)]
                returned_nums = [int(item.get("page", -1)) for item in valid_entries]
                if set(returned_nums) != set(batch_pages) and len(valid_entries) == len(batch_pages):
                    for item, true_num in zip(valid_entries, batch_pages):
                        item["page"] = true_num

                return valid_entries, model_name

            except Exception as e:
                short_err = f"{type(e).__name__}: {str(e)[:80]}"
                print(f"    [Pages {batch_pages[0]}-{batch_pages[-1]}] {model_name} hiccup ({short_err}). Switching...")
                continue

        print(f"    [Pages {batch_pages[0]}-{batch_pages[-1]}] All models busy. Waiting 15s...")
        time.sleep(15)

    raise RuntimeError(f"All vision models were busy for pages {batch_pages}.")


# Worker task: Runs inside ThreadPoolExecutor (handles ONE 2-page batch end-to-end)
def process_scanned_batch(batch_pages, pdf_bytes):
    batch_start = time.time()
    print(f"  -> Worker started: Pages {batch_pages[0]} to {batch_pages[-1]}...")

    client = make_client()
    try:
        # Step A: Read all pages in this batch in ONE Vision request
        pages_list, used_model = read_pdf_batch_with_fallback(client, pdf_bytes, batch_pages)

        # Step B: Cut each page into overlapping chunks
        batch_meta, batch_texts = [], []
        seen_in_batch = set()
        for entry in pages_list:
            p_num = int(entry.get("page", -1))
            p_text = str(entry.get("text", "")).strip()
            if p_num not in batch_pages or p_num in seen_in_batch or not p_text:
                continue
            seen_in_batch.add(p_num)
            for idx, chunk in enumerate(split_into_chunks(p_text)):
                batch_meta.append((p_num, idx + 1, chunk))
                batch_texts.append(chunk)

        if not batch_texts:
            return batch_pages, [], used_model, round(time.time() - batch_start, 1)

        # Step C: Embed all chunks from this batch in ONE Embedding request
        emb_res = embed_with_retry(client, batch_texts)
        new_items = [
            {
                "id": f"p{p_num}_c{c_idx}",
                "page": p_num,
                "text": chunk,
                "embedding": emb.values,
            }
            for (p_num, c_idx, chunk), emb in zip(batch_meta, emb_res.embeddings)
        ]
        return batch_pages, new_items, used_model, round(time.time() - batch_start, 1)
    finally:
        client.close()


# 2. Load existing progress (keeps Pages 1-24 already saved!)
if os.path.exists(INDEX_FILE):
    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        index_data = json.load(f)
else:
    index_data = []

done_pages = {item["page"] for item in index_data}

if not os.path.exists(PDF_PATH):
    print(f"ERROR: Could not find '{PDF_PATH}' in this folder.")
    exit()

# 3. MAIN THREAD ONLY: Open PDF, separate typed vs scanned, and slice mini-PDF bytes
doc = pymupdf.open(PDF_PATH)
total_pages = len(doc)
typed_pages = []
scanned_pages = []

for page_idx in range(total_pages):
    page_num = page_idx + 1
    if page_num in done_pages:
        continue
    text = doc[page_idx].get_text().strip()
    if len(text) >= 30:
        typed_pages.append((page_num, text))
    else:
        scanned_pages.append(page_num)

# Pre-build the 2-page mini-PDF byte chunks safely on the main thread
scanned_batches = []
for i in range(0, len(scanned_pages), PAGES_PER_BATCH):
    batch_pages = scanned_pages[i : i + PAGES_PER_BATCH]
    sub_doc = pymupdf.open()
    for p_num in batch_pages:
        sub_doc.insert_pdf(doc, from_page=p_num - 1, to_page=p_num - 1)
    pdf_bytes = sub_doc.tobytes(garbage=4, deflate=True)
    sub_doc.close()
    scanned_batches.append((batch_pages, pdf_bytes))

doc.close()

print(
    f"PDF: {PDF_PATH} ({total_pages} pages) | Already saved: {len(done_pages)} | "
    f"Typed left: {len(typed_pages)} | Scanned batches left: {len(scanned_batches)} "
    f"(running {MAX_WORKERS} at a time)\n"
)

overall_start = time.time()

# 4A. Handle any typed pages locally in under 1 second (zero Vision API calls)
if typed_pages:
    t0 = time.time()
    meta, texts = [], []
    for p_num, p_text in typed_pages:
        for idx, chunk in enumerate(split_into_chunks(p_text)):
            meta.append((p_num, idx + 1, chunk))
            texts.append(chunk)

    client = make_client()
    try:
        emb_res = embed_with_retry(client, texts)
    finally:
        client.close()

    for (p_num, c_idx, chunk), emb in zip(meta, emb_res.embeddings):
        index_data.append({"id": f"p{p_num}_c{c_idx}", "page": p_num, "text": chunk, "embedding": emb.values})
        done_pages.add(p_num)
    save_index_safely(index_data)
    print(f"Indexed {len(typed_pages)} typed pages locally in {round(time.time() - t0, 1)}s!\n")

# 4B. Run up to 3 scanned batches AT THE SAME TIME using ThreadPoolExecutor
failed_batches = []
if scanned_batches:
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_pages = {
            executor.submit(process_scanned_batch, batch_pages, pdf_bytes): batch_pages
            for batch_pages, pdf_bytes in scanned_batches
        }

        # MAIN THREAD ONLY: Collect finished batches and save checkpoint immediately
        for future in as_completed(future_to_pages):
            expected_pages = future_to_pages[future]
            try:
                batch_pages, new_items, used_model, elapsed = future.result()
                added_count = 0
                for item in new_items:
                    if item["page"] not in done_pages:
                        index_data.append(item)
                        added_count += 1
                for item in new_items:
                    done_pages.add(item["page"])

                save_index_safely(index_data)
                print(
                    f"  [OK] Saved {added_count} chunks for Pages {batch_pages[0]}-{batch_pages[-1]} "
                    f"in {elapsed}s using {used_model}."
                )
            except Exception as e:
                failed_batches.append(expected_pages)
                print(f"  [FAIL] Pages {expected_pages[0]}-{expected_pages[-1]} failed: {e}")

total_elapsed = round(time.time() - overall_start, 1)
print(f"\nFinished in {total_elapsed}s! Total searchable chunks saved in {INDEX_FILE}: {len(index_data)}")
if failed_batches:
    print(f"Note: {len(failed_batches)} batch(es) failed ({failed_batches}). Run 'python index_notes.py' again to retry only those pages.")