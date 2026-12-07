"""
Content Extractor Module
========================
Extracts text content from uploaded files (<5MB) and web URLs,
then composes an enriched query string for the Prompt Journey Agent.
"""

import os
import io
import requests
from bs4 import BeautifulSoup
from typing import Optional

# Maximum allowed file size: 5 MB
MAX_FILE_SIZE = 5 * 1024 * 1024

# Maximum characters to keep from scraped URL content
DEFAULT_URL_MAX_CHARS = 15_000


# ── File Content Extraction ──────────────────────────────────────────────────


def extract_file_content(file_bytes: bytes, filename: str) -> str:
    """Extract text content from uploaded file bytes based on file extension.

    Supported formats:
        - Plain text: .txt, .md, .csv, .json, .log
        - PDF: .pdf (via PyPDF2)
        - DOCX: .docx (via python-docx)
        - Fallback: attempt UTF-8 decode for unknown extensions

    Args:
        file_bytes: Raw bytes of the uploaded file.
        filename: Original filename (used to detect extension).

    Returns:
        Extracted text content as a string.

    Raises:
        ValueError: If file exceeds MAX_FILE_SIZE (5 MB) or is empty.
    """
    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError(
            f"File '{filename}' exceeds the 5 MB limit "
            f"({len(file_bytes):,} bytes provided)."
        )

    if len(file_bytes) == 0:
        raise ValueError(f"File '{filename}' is empty (0 bytes).")

    ext = os.path.splitext(filename)[1].lower()

    # ── Plain text formats ──
    if ext in (".txt", ".md", ".csv", ".json", ".log"):
        return file_bytes.decode("utf-8", errors="replace").strip()

    # ── PDF extraction ──
    elif ext == ".pdf":
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            raise ImportError(
                "PyPDF2 is required for PDF extraction. "
                "Install it with: pip install PyPDF2"
            )
        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text.strip())
        return "\n\n".join(pages_text).strip()

    # ── DOCX extraction ──
    elif ext == ".docx":
        try:
            from docx import Document
        except ImportError:
            raise ImportError(
                "python-docx is required for DOCX extraction. "
                "Install it with: pip install python-docx"
            )
        doc = Document(io.BytesIO(file_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs).strip()

    # ── Fallback: try as plain text ──
    else:
        return file_bytes.decode("utf-8", errors="replace").strip()


# ── URL Content Extraction ───────────────────────────────────────────────────


def extract_url_content(url: str, max_chars: int = DEFAULT_URL_MAX_CHARS) -> str:
    """Scrape and extract main text content from a web URL.

    Strips navigation, scripts, styles, headers, footers, and sidebars.
    Prefers <article> or <main> content blocks, falls back to <body>.

    Args:
        url: The URL to scrape.
        max_chars: Maximum characters to return (default 15,000).

    Returns:
        Cleaned text content from the page, truncated to max_chars.

    Raises:
        requests.RequestException: On network errors or non-2xx responses.
        ValueError: If URL is empty.
    """
    if not url or not url.strip():
        raise ValueError("URL cannot be empty.")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Sec-Ch-Ua": '"Chromium";v="124", "Google Chrome";v="124"',
        "Sec-Ch-Ua-Mobile": "?0",
        "Sec-Ch-Ua-Platform": '"Windows"',
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Upgrade-Insecure-Requests": "1",
    }

    try:
        resp = requests.get(url.strip(), headers=headers, timeout=15)
        resp.raise_for_status()
    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response is not None else "Unknown"
        if status_code == 403:
            raise RuntimeError(
                f"The website at '{url}' blocked automated scraping (403 Forbidden). "
                f"Sites with bot security (like Tesla or Cloudflare-protected pages) cannot be scraped via direct HTTP requests. "
                f"Please copy-paste the text directly into user_query or upload a document."
            )
        elif status_code == 404:
            raise RuntimeError(f"The webpage at '{url}' was not found (404 Not Found). Please check the URL.")
        else:
            raise RuntimeError(f"HTTP {status_code} error while accessing '{url}': {str(e)}")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Failed to connect to '{url}': {str(e)}")

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove noise elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    # Prefer <article> or <main>, fallback to <body>
    main_content = soup.find("article") or soup.find("main") or soup.find("body")
    if main_content:
        text = main_content.get_text(separator="\n", strip=True)
    else:
        text = soup.get_text(separator="\n", strip=True)

    # Collapse excessive blank lines
    lines = [line for line in text.splitlines() if line.strip()]
    text = "\n".join(lines)

    # Truncate to protect LLM context window
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[... content truncated at 15,000 characters ...]"

    return text.strip()


# ── Enriched Query Builder ───────────────────────────────────────────────────


def build_enriched_query(
    user_query: str,
    file_text: Optional[str] = None,
    file_name: Optional[str] = None,
    url_text: Optional[str] = None,
    url: Optional[str] = None,
    rag_summary: Optional[str] = None,
) -> str:
    """Compose an enriched query by prepending extracted file/URL content.

    Uses clear delimiters so the LLM can distinguish injected context
    from the user's actual marketing research query.

    Args:
        user_query: The user's original marketing research query.
        file_text: Extracted text from attached file (for small files).
        file_name: Original filename of the attachment (or None).
        url_text: Extracted text from scraped URL (or None).
        url: The reference URL string (or None).
        rag_summary: Short summary or preview for large files indexed in RAG.

    Returns:
        The enriched query string with delimited context blocks,
        or the raw user_query if no attachments were provided.
    """
    parts = []

    if rag_summary and rag_summary.strip():
        label = file_name or "uploaded_file"
        parts.append(
            f"=== ATTACHED LARGE FILE CONTEXT (from: {label}) ===\n"
            f"{rag_summary.strip()}\n"
            f"[NOTE: This is a large document that has been indexed. Use the `search_uploaded_document` tool to retrieve specific passages or details.]\n"
            f"=== END FILE CONTEXT ==="
        )
    elif file_text and file_text.strip():
        label = file_name or "uploaded_file"
        parts.append(
            f"=== ATTACHED FILE CONTEXT (from: {label}) ===\n"
            f"{file_text.strip()}\n"
            f"=== END FILE CONTEXT ==="
        )

    if url_text and url_text.strip():
        label = url or "reference_url"
        parts.append(
            f"=== ATTACHED URL CONTEXT (from: {label}) ===\n"
            f"{url_text.strip()}\n"
            f"=== END URL CONTEXT ==="
        )

    if parts:
        parts.append(f"--- USER MARKETING RESEARCH QUERY ---\n{user_query.strip()}")
        return "\n\n".join(parts)
    else:
        return user_query.strip()

