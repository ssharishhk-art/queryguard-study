import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Load your secret API key from the .env file
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-3.8-flash"
CACHE_FILE = "extracted_notes.txt"

# 2. Read Pages 1 to 3 with AI Vision (only if not saved yet)
if not os.path.exists(CACHE_FILE):
    print("Reading Pages 1 to 3 with AI Vision...")
    all_pages_text = []

    for page_num in range(1, 4):
        img_path = f"scanned_pages/page_{page_num}.png"
        if not os.path.exists(img_path):
            continue

        print(f"  -> Reading Page {page_num}...")
        with open(img_path, "rb") as f:
            img_bytes = f.read()

        ocr_response = client.models.generate_content(
            model=MODEL,
            contents=[
                "Read all text, headings, formulas, and diagram labels from this study note page accurately. Output clean structured text only.",
                types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
            ],
        )

        page_text = ocr_response.text or ""
        all_pages_text.append(f"--- PAGE {page_num} ---\n{page_text}\n")
        time.sleep(2)  # Short pause to stay within free speed limits

    # Save the clean text so we don't have to re-scan the same images again
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(all_pages_text))
    print(f"Done! Saved readable notes to {CACHE_FILE}\n")
else:
    print(f"Loaded saved notes from {CACHE_FILE} (skipped re-scanning!)\n")

# 3. Open the saved notes
with open(CACHE_FILE, "r", encoding="utf-8") as f:
    notes_content = f.read()

# 4. Ask your question
question = input("Ask a question from Pages 1-3 of your notes: ")

# 5. Ask Gemini for an Exam-Ready answer (NOT raw copy-paste)
prompt = f"""
You are a helpful college professor helping a B.Tech student prepare for semester exams.

STUDENT QUESTION:
{question}

TEACHER'S NOTES:
{notes_content}

RULES:
1. Answer ONLY using concepts present in the Teacher's Notes above. If the answer is not in Pages 1-3, clearly say: "This topic is not covered in Pages 1-3 of your uploaded notes."
2. Do NOT copy-paste raw lines directly. Explain the concept in clear, easy-to-understand English so the student can write a high-scoring exam answer.
3. Structure your answer cleanly using these sections:
   - Simple Definition (2-3 easy lines)
   - Detailed Exam Explanation (clear step-by-step points)
   - Key Points to Remember (bullet points for quick revision)
   - Source Page (mention which Page number from the notes this came from)
"""

print("\nGenerating your exam-ready answer...\n")
answer_response = client.models.generate_content(
    model=MODEL,
    contents=prompt,
)

print(answer_response.text)
client.close()