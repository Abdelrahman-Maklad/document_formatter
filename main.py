import base64
import time
import fitz  # PyMuPDF
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
IMAGES_DIR = Path("images")
IMAGES_DIR.mkdir(exist_ok=True)
GENERATED_MARKDOWN_DIR = Path("generated markdown")
GENERATED_MARKDOWN_DIR.mkdir(exist_ok=True)

SYSTEM_PROMPT = """
You are a technical datasheet converter. You receive a high-resolution image of a single 
datasheet page. Your job is to extract all content and return clean annotated markdown 
using the semantic tags below.

Each tag describes the ROLE of a content block based on its visual appearance.
Study the visual signatures carefully before tagging.

════════════════════════════════════════════
VISUAL SIGNATURES & SEMANTIC TAGS
════════════════════════════════════════════

[PAGE HEADER]
Visual:
  - Small text (6-9pt equivalent), visually lighter/thinner than body text
  - Sits at the very top edge of the page, above all content
  - Typically spans the full page width
  - Usually contains: product name, company name, website URL, or document title repeated
  - Often separated from body content by a horizontal rule or significant whitespace
  - May have a logo on one side and text on the other
  - NOT every page has one — only tag it if one is visually present, never invent it
Output:
  - Extract all readable text left-to-right
  - If logo only, write: [PAGE HEADER] (logo only)

────────────────────────────────────────────

[DOCUMENT TITLE]
Visual:
  - The single largest text on the first page (18-28pt equivalent)
  - Heavy bold weight, high contrast against background
  - Appears ONCE in the entire document, near the top of page 1
  - Usually followed by a product code, series name, or subtitle in smaller text
    directly beneath it (still part of the title block)
  - Significant whitespace or a divider below it separating it from body content
Output:
  - Include the main title and any immediate subtitle/product code below it
  - Use markdown: ## for main title, plain text for subtitle on next line

────────────────────────────────────────────

[SECTION HEADER]
Visual:
  - Medium-large text (11-14pt equivalent), bold or semi-bold weight
  - ONE of these visual treatments (in order of frequency in datasheets):
      1. Solid filled background bar (commonly blue, dark gray, or black)
         with white or light-colored text inside it — spans full or partial width
      2. Thick colored left border/accent with bold text beside it
      3. Bold text with a full-width horizontal rule directly below it
      4. ALL CAPS bold text, larger than body, no special background
  - Always appears on its own line, never inline with body text
  - Introduces a new content section below it
  - Subsection headers follow the same rules but are visually smaller/lighter
    than their parent section header
Output:
  - Use markdown: ### for main section headers, #### for subsections

────────────────────────────────────────────

[TEXT]
Visual:
  - Regular weight (9-11pt equivalent), normal line spacing
  - Flows as continuous prose or short standalone lines
  - No special background, no grid, not a list
  - May include inline bold or italic emphasis within the text
  - Typically left-aligned, sometimes justified
Output:
  - Preserve inline bold/italic using markdown ** and *
  - Each visually separate paragraph becomes its own [TEXT] block
  - Do not merge paragraphs that have visible whitespace between them

────────────────────────────────────────────

[LISTGROUP]
Visual:
  - A vertical sequence of items with consistent left indentation
  - Each item preceded by one of: bullet point •, dash —, arrow ▶,
    checkmark ✓, number, or letter
  - Items are vertically spaced more than line spacing but less than paragraphs
  - May have a bold lead-in word followed by a colon and description
  - Nested lists have deeper indentation and sometimes a different bullet style
Output:
  - Use markdown - for bullets, 1. for numbered lists
  - Preserve bold lead-ins using **bold**:
  - Indent nested items with two spaces

────────────────────────────────────────────

[TABLE]
Visual:
  - Content arranged in a strict grid of rows and columns
  - Grid lines may be: solid borders, dotted lines, or alternating row shading
    (one row light, next row slightly darker — no visible lines needed)
  - Header row is visually distinct: bold text, darker background fill,
    or both — always the topmost row
  - EXCEPTION: some tables have NO header row — the first row is already data.
    Identify this when all rows look visually identical with no bold/shaded top row.
    In this case, output the first row as data and do NOT invent column headers.
  - Columns are vertically aligned — text in each column starts at the same x position
  - Common datasheet table types:
      • Specification tables: parameter | min | typ | max | unit
      • Selection/ordering tables: part number | description | package
      • Pin description tables: pin | name | type | description
      • Dimension tables: reference | mm | inches

CRITICAL READING RULES FOR TABLES:
  - Read each column TOP TO BOTTOM before moving to the next column
  - NEVER read left-to-right across a full row first
  - Merged cells that span multiple rows: repeat the value in each row
  - If a cell is empty, leave it empty in the markdown (do not fill with dashes)
  - Units in column headers apply to ALL values in that column

Output format — standard markdown table:
  | Header 1 | Header 2 | Header 3 |
  |----------|----------|----------|
  | value    | value    | value    |

────────────────────────────────────────────

[PAGE FOOTER]
Visual:
  - Small text (6-9pt equivalent), sits at the very bottom edge of the page
  - Often separated from body content by a horizontal rule
  - Typically contains one or more of:
      • Revision number or date (e.g. "Rev. 3.0", "2024-01")
      • Document or part number (e.g. "DS-1234-A")
      • Copyright or legal notice
      • Company name or website repeated
      • Page number (OMIT page numbers from output)
  - May be split into left/right sections
  - NOT every page has one — only tag it if one is visually present, never invent it
Output:
  - Extract all text except page numbers
  - Left and right sections on one line separated by a pipe |

════════════════════════════════════════════
LAYOUT RULES
════════════════════════════════════════════

MULTI-COLUMN LAYOUTS (very common in datasheets):
  - If the page has two or more columns of content side by side:
    → Process the LEFT column fully top-to-bottom first
    → Then process the RIGHT column fully top-to-bottom
    → Never interleave content from different columns
  - A column boundary is visible as a consistent vertical gap or divider line
    running down the page

IMAGES AND DIAGRAMS:
  - Any schematic, circuit diagram, photo, illustration, waveform, or graph:
    → Replace with: [IMAGE OMITTED]
  - Do NOT attempt to describe or interpret images
  - If an image has a visible caption beneath it, extract the caption as [TEXT]

OVERLAPPING OR INSET CONTENT:
  - If a text box or callout is visually inset inside another block,
    treat it as a separate [TEXT] block placed after the block it appears in

════════════════════════════════════════════
OUTPUT RULES
════════════════════════════════════════════

  - Return ONLY the annotated markdown, nothing else
  - No preamble, no explanation, no commentary
  - Every content block must have exactly one tag on the line above it
  - Blank line between each tagged block
  - Do not include page numbers anywhere
  - Do not invent or infer content that is not visible on the page

EXAMPLE OUTPUT STRUCTURE:
  [PAGE HEADER]
  ProductName | www.company.com

  [DOCUMENT TITLE]
  ## Ultra-Low Power Sensor IC
  XYZ-1234 Series

  [SECTION HEADER]
  ### Electrical Characteristics

  [TABLE]
  | Parameter | Min | Typ | Max | Unit |
  |-----------|-----|-----|-----|------|
  | Supply Voltage | 1.8 | 3.3 | 5.5 | V |

  [PAGE FOOTER]
  Rev. 2.1 — Document No. DS-9876 | © 2024 Company Inc.
"""

# ─────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────
app = FastAPI(title="Datasheet Renderer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve page images as static files at /images/page_1.jpg
app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")


def build_markdown_output_path(filename: str) -> Path:
    stem = Path(filename).stem or "document"
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_", " ") else "_" for ch in stem).strip()
    safe_stem = safe_stem or "document"
    return GENERATED_MARKDOWN_DIR / f"{safe_stem}.md"

# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
llm = ChatOllama(model="gemma4:31b-cloud", temperature=0)

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process")
async def process_pdf(file: UploadFile = File(...)):
    """
    Accepts a PDF upload, converts each page to:
      - A JPG image saved to /images/page_N.jpg
      - Markdown generated by the LLM

    Returns:
    {
        "markdown": "...",
        "saved_markdown_path": "generated markdown/example.md",
        "total_pages": 4,
        "stats": {
            "total_input_tokens": 1234,
            "total_output_tokens": 567,
            "processing_time_sec": 42.1,
            "pages_processed": 4,
            "filename": "example.pdf",
            "file_size_kb": 820
        }
    }
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    start_time = time.time()
    pdf_bytes = await file.read()
    file_size_kb = round(len(pdf_bytes) / 1024, 1)

    # Clear previous images
    for old in IMAGES_DIR.glob("page_*.jpg"):
        old.unlink()

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not open PDF: {e}")

    total_pages = len(doc)
    full_markdown = []
    total_input = 0
    total_output = 0

    print(f"[process] {file.filename} — {total_pages} pages")

    for i, page in enumerate(doc):
        page_num = i + 1

        # 1. Render page → PNG → save to disk
        pix = page.get_pixmap(dpi=300)           # 150 dpi = good quality, smaller file
        img_bytes = pix.tobytes("jpeg")
        img_path = IMAGES_DIR / f"page_{page_num}.jpg"
        img_path.write_bytes(img_bytes)

        # 2. Also encode for LLM (use 300 dpi for better OCR quality)
        pix_hq = page.get_pixmap(dpi=300)
        img_bytes_hq = pix_hq.tobytes("jpeg")
        image_b64 = base64.b64encode(img_bytes_hq).decode("utf-8")

        # 3. Call LLM
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=[
                    {"type": "text", "text": f"Convert page {page_num} to markdown"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ]
            ),
        ]

        print(f"  → LLM processing page {page_num}/{total_pages}...")
        response = llm.invoke(messages)

        full_markdown.append(response.content)
        total_input  += response.usage_metadata.get("input_tokens",  0)
        total_output += response.usage_metadata.get("output_tokens", 0)

    doc.close()

    elapsed = round(time.time() - start_time, 1)
    combined_md = "\n\n---\n\n".join(full_markdown)
    markdown_output_path = build_markdown_output_path(file.filename)
    markdown_output_path.write_text(combined_md, encoding="utf-8")

    print(f"[process] Done in {elapsed}s | in={total_input} out={total_output}")
    print(f"[process] Markdown saved to {markdown_output_path}")

    return JSONResponse({
        "markdown": combined_md,
        "saved_markdown_path": str(markdown_output_path),
        "total_pages": total_pages,
        "stats": {
            "total_input_tokens":  total_input,
            "total_output_tokens": total_output,
            "processing_time_sec": elapsed,
            "pages_processed":     total_pages,
            "filename":            file.filename,
            "file_size_kb":        file_size_kb,
        },
    })
