#!/usr/bin/env python3
import csv
import re
from PyPDF2 import PdfReader

def flatten_outline(items):
    for item in items:
        if isinstance(item, list):
            yield from flatten_outline(item)
        else:
            yield item

def make_chapter_csv(pdf_path, csv_path):
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)

    outline = getattr(reader, "outline", None) or getattr(reader, "outlines", None)
    if not outline:
        raise RuntimeError("This PDF does not appear to have bookmarks/outlines.")

    # Keep only the first start page seen for each chapter number
    chapter_starts = {}

    for item in flatten_outline(outline):
        title = getattr(item, "title", str(item)).strip()
        m = re.match(r"^\s*chapter\s+(\d+)\b", title, re.IGNORECASE)
        if not m:
            continue

        chapter_num = int(m.group(1))
        try:
            start_page = reader.get_destination_page_number(item) + 1
        except Exception:
            continue

        # Keep earliest occurrence only
        if chapter_num not in chapter_starts or start_page < chapter_starts[chapter_num][2]:
            chapter_starts[chapter_num] = (chapter_num, title, start_page)

    if not chapter_starts:
        raise RuntimeError("No chapter bookmarks matched 'Chapter N'.")

    # Sort chapters by chapter number, then compute ranges
    chapters = [chapter_starts[n] for n in sorted(chapter_starts)]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Chapter", "Start", "End"])

        for i, (chapter_num, title, start_page) in enumerate(chapters):
            if i < len(chapters) - 1:
                end_page = chapters[i + 1][2] - 1
            else:
                end_page = total_pages

            if end_page >= start_page:
                writer.writerow([chapter_num, start_page, end_page])
                print(f"{title}: {start_page}-{end_page}")

    print(f"\nWrote {csv_path}")
    return csv_path
