"""Build the corpus metadata CSV by re-fetching arXiv metadata.

Reads the arXiv IDs embedded in the downloaded PDF filenames
(``<arxiv_id>_<clean_title>.pdf``) and queries the arXiv API to produce
``data/metadata.csv`` with the dataset contract columns:

    paper_id, title, authors, venue, year, pdf_path, url, topics

Venue is always "arXiv"; ``topics`` are the arXiv subject categories.
Run from the repository root:

    python -m data.build_metadata
"""

from __future__ import annotations

import csv
import os
import re
import time
from pathlib import Path

import arxiv

PDF_DIR = Path("data/arxiv_cs_ai_pdfs")
OUTPUT_CSV = Path("data/metadata.csv")
BATCH_SIZE = 50  # arXiv API allows batched id_list lookups
DELAY_SECONDS = 3  # courteous delay between batches

# Matches e.g. "2607.00481v1" at the start of a filename.
ID_RE = re.compile(r"^(\d{4}\.\d{4,5}(?:v\d+)?)_")


def parse_pdf_ids(pdf_dir: Path) -> dict[str, str]:
    """Map arXiv id -> local pdf path for every PDF in ``pdf_dir``."""
    id_to_path: dict[str, str] = {}
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        match = ID_RE.match(pdf.name)
        if not match:
            print(f"  [warn] could not parse arXiv id from: {pdf.name}")
            continue
        # Strip the version suffix (v1, v2, ...) for the canonical id.
        arxiv_id = match.group(1).split("v")[0]
        id_to_path[arxiv_id] = str(pdf)
    return id_to_path


def chunked(items: list[str], size: int) -> list[list[str]]:
    """Split ``items`` into sub-lists of at most ``size`` elements."""
    return [items[i : i + size] for i in range(0, len(items), size)]


def fetch_metadata(ids: list[str]) -> dict[str, arxiv.Result]:
    """Fetch arXiv metadata for ``ids``, keyed by canonical (versionless) id."""
    client = arxiv.Client(page_size=BATCH_SIZE, delay_seconds=DELAY_SECONDS)
    results: dict[str, arxiv.Result] = {}
    for batch in chunked(ids, BATCH_SIZE):
        print(f"  fetching {len(batch)} ids...")
        search = arxiv.Search(id_list=batch)
        for result in client.results(search):
            canonical = result.get_short_id().split("v")[0]
            results[canonical] = result
        time.sleep(DELAY_SECONDS)
    return results


def write_csv(
    id_to_path: dict[str, str],
    metadata: dict[str, arxiv.Result],
    output: Path,
) -> int:
    """Write the metadata CSV; returns the number of rows written."""
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["paper_id", "title", "authors", "venue", "year", "pdf_path", "url", "topics"]
        )
        for arxiv_id, pdf_path in sorted(id_to_path.items()):
            result = metadata.get(arxiv_id)
            if result is None:
                print(f"  [warn] no arXiv metadata for {arxiv_id}; writing partial row")
                writer.writerow([arxiv_id, "", "", "arXiv", "", pdf_path, "", ""])
                rows += 1
                continue
            authors = "; ".join(a.name for a in result.authors)
            topics = "; ".join(result.categories)
            title = " ".join(result.title.split())  # collapse whitespace/newlines
            writer.writerow(
                [
                    arxiv_id,
                    title,
                    authors,
                    "arXiv",
                    result.published.year if result.published else "",
                    pdf_path,
                    result.pdf_url,
                    topics,
                ]
            )
            rows += 1
    return rows


def main() -> None:
    if not PDF_DIR.is_dir():
        raise SystemExit(f"PDF directory not found: {PDF_DIR.resolve()}")

    print(f"Scanning {PDF_DIR} for PDFs...")
    id_to_path = parse_pdf_ids(PDF_DIR)
    print(f"Found {len(id_to_path)} papers with parseable arXiv ids.")

    print("Fetching metadata from arXiv...")
    metadata = fetch_metadata(list(id_to_path))
    print(f"Retrieved metadata for {len(metadata)} papers.")

    rows = write_csv(id_to_path, metadata, OUTPUT_CSV)
    print(f"Wrote {rows} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
