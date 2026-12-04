import os
import pymupdf

# 1. Open the PDF file
pdf_path = "sample_notes.pdf"
doc = pymupdf.open(pdf_path)

# Create a folder to save any handwritten/scanned pages as images
os.makedirs("scanned_pages", exist_ok=True)

print(f"Opened {pdf_path} | Total pages: {len(doc)}\n")

# 2. Check each page one by one
for page_index, page in enumerate(doc):
    page_num = page_index + 1
    text = page.get_text().strip()

    # 3. Decide if the page is typed text or handwritten/image-based
    if len(text) < 30:
        print(f"Page {page_num}: HANDWRITTEN / IMAGE PAGE -> Saving as PNG for AI Vision...")
        pix = page.get_pixmap(dpi=150)
        pix.save(f"scanned_pages/page_{page_num}.png")
    else:
        preview = text[:120].replace("\n", " ")
        print(f"Page {page_num}: TYPED TEXT ({len(text)} chars) -> \"{preview}...\"")

doc.close()