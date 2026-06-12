#!/usr/bin/env python3
"""
Extract chapters 18-47 from Biology2e.pdf based on page ranges in chapter_pages.csv
"""

import argparse
import csv
import os
from pathlib import Path

from PyPDF2 import PdfReader, PdfWriter

from cvs_chapters import make_chapter_csv


def extract_chapters(pdf_path, csv_path):
    """
    Extract chapters from a PDF file based on page ranges in a CSV file.

    Args:
        pdf_path: Path to the input PDF file
        csv_path: Path to the CSV file with chapter page ranges
        output_dir: Directory to save extracted chapters
    """
    textbook_name = Path(pdf_path).stem
    output_dir = textbook_name
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    # Read the PDF file
    print(f"Reading PDF: {pdf_path}")
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    print(f"Total pages in PDF: {total_pages}")
    print(csv_path)

    # Read chapter information from CSV
    chapters = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        csv_reader = csv.DictReader(f)
        for row in csv_reader:
            chapter_num = int(row['Chapter'])
            start_page = int(row['Start'])
            end_page = int(row['End'])
            chapters.append((chapter_num, start_page, end_page))

    print(f"\nExtracting {len(chapters)} chapters...")

    # Extract each chapter
    for chapter_num, start_page, end_page in chapters:
        # Convert to 0-based indexing (PyPDF2 uses 0-indexed arrays, but CSV has 1-based page numbers)
        start_idx = start_page - 1
        end_idx = end_page - 1

        # Validate page range
        if start_idx < 0 or end_idx >= total_pages:
            print(f"Warning: Chapter {chapter_num} (pages {start_page}-{end_page}) is out of range. Skipping.")
            continue

        # Create a new PDF writer for this chapter
        writer = PdfWriter()

        # Add pages to the writer
        for page_idx in range(start_idx, end_idx + 1):
            writer.add_page(reader.pages[page_idx])

        # Save the chapter
        output_path = os.path.join(output_dir, f"c{chapter_num}-{textbook_name}.pdf")
        with open(output_path, 'wb') as output_file:
            writer.write(output_file)

        page_count = end_idx - start_idx + 1
        print(f"Chapter {chapter_num}: pages {start_page}-{end_page} ({page_count} pages) -> {output_path}")

    print(f"\nExtraction complete! Chapters saved to '{output_dir}/' directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract chapter PDFs from a source PDF using page ranges from a CSV file."
    )
    parser.add_argument(
        "pdf_file",
        nargs="?",
        default="Calculus_Vol3.pdf",
        help="Path to the source PDF file",
    )
    args = parser.parse_args()

    pdf_file = args.pdf_file

    # Check if files exist
    if not os.path.exists(pdf_file):
        print(f"Error: PDF file '{pdf_file}' not found!")
        exit(1)

    csv_file = make_chapter_csv(pdf_file, f"{Path(pdf_file).stem}_pages.csv")
    # Extract chapters
    extract_chapters(pdf_file, csv_file)
