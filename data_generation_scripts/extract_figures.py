#!/usr/bin/env python3
import argparse
from pathlib import Path
import fitz  # PyMuPDF
import os
import re


# -------------------------
# HELPERS
# -------------------------

def clean_figure_name(caption_text):
    """
    Extract figure label and normalize to 'Figure X.Y'
    """
    match = re.search(r"^(figure|fig)\.?\s+([\w\.\-]+)", caption_text.strip(), re.IGNORECASE)
    if not match:
        return None

    number = match.group(2)
    return f"Figure {number}"


def make_unique_path(outdir, filename):
    """
    Prevent overwriting duplicate filenames
    """
    path = Path(outdir) / filename
    counter = 2

    while path.exists():
        path = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        counter += 1

    return path


# -------------------------
# CORE FUNCTION
# -------------------------

def extract_figures(pdf_path, textbook):
    outdir = Path("figures") / textbook / Path(pdf_path).stem
    os.makedirs(outdir, exist_ok=True)

    print(f"\nProcessing PDF: {pdf_path}")

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print("ERROR: cannot open PDF:", e)
        return

    fig_count = 1

    for page_num, page in enumerate(doc):
        print(f"\n--- Page {page_num + 1} ---")

        blocks = page.get_text("blocks")
        blocks = sorted(blocks, key=lambda b: (b[1], b[0]))

        caption_blocks = []

        # Detect captions (case-insensitive)
        for i, b in enumerate(blocks):
            text = b[4].strip()
            if re.match(r"^(figure|fig)\.?\b", text, re.IGNORECASE):
                caption_blocks.append((i, b, text))

        if not caption_blocks:
            print("No captions found on this page.")
            continue

        print(f"Found {len(caption_blocks)} caption(s)")

        for caption_idx, caption_block, caption_text in caption_blocks:
            print(f"Caption: {caption_text[:80]}...")

            caption_rect = fitz.Rect(caption_block[:4])

            # Find block above caption
            prev_block = None
            for b in reversed(blocks):
                if b[3] < caption_rect.y0 and b[4].strip():
                    prev_block = fitz.Rect(b[:4])
                    break

            if prev_block is None:
                print("  No upper block found.")
                continue

            # Crop region
            fig_rect = fitz.Rect(0, prev_block.y1, page.rect.width, caption_rect.y0)

            pix = page.get_pixmap(clip=fig_rect, dpi=300)

            # Generate filename
            fig_name = clean_figure_name(caption_text)
            if fig_name:
                filename = f"{fig_name}.png"
            else:
                filename = f"page{page_num+1}_fig{fig_count}.png"

            out_path = make_unique_path(outdir, filename)
            pix.save(out_path)

            print(f"  Saved: {out_path}")
            fig_count += 1

    print("\nDONE.")


# -------------------------
# MAIN
# -------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", help="Path to PDF file OR folder")

    args = parser.parse_args()
    input_path = Path(args.input_path)
    textbook = Path(input_path).stem
    print("SCRIPT RUNNING...")
    print(f"Input: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() == ".pdf":
            extract_figures(input_path, textbook)
        else:
            print("Error: File is not a PDF.")

    elif input_path.is_dir():
        pdf_files = list(input_path.glob("*.pdf"))

        if not pdf_files:
            print("No PDF files found in folder.")
        else:
            print(f"Found {len(pdf_files)} PDF(s)")
            for pdf in pdf_files:
                extract_figures(pdf, textbook)

    else:
        print("Error: Path does not exist.")

    print("\nSCRIPT FINISHED.")