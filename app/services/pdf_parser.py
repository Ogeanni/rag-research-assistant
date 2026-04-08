from pathlib import Path
import fitz
from dataclasses import dataclass, field


@dataclass
class ParsedDocument:
    """
    The output of parsing a PDF.
    """
    filename: str
    pages: list[str]
    metadata: dict = field(default_factory=dict)


    @property
    def full_text(self) -> str:
        """This will join all pages into one string."""
        return "\n\n".join(self.pages)
    
    @property
    def page_count(self) -> int:
        return len(self.pages)
    

class PDFParseError(Exception):
    """Raised when we can't parse the PDF cleanly."""
    pass

def parse_pdf_from_path(file_path: str | Path) -> ParsedDocument:
    """
    This function will 
    1. Parse a PDF file path
    2. Returns ParsedDocument with one entry per page OR
    3. Raises PDFParseError if the file can't be open or has no extractable text
    """
    path = Path(file_path)

    if not path.exists():
        raise PDFParseError(f"FIle not found {file_path}")
    
    if path.suffix.lower() != ".pdf":
        raise PDFParseError(f"Expected a .pdf file, got {file_path}")
    
    try:
        doc = fitz.open(str(path))
    except Exception as e:
        raise PDFParseError(f"Could not open pdf: {e}") from e
    
    return _extract_pages(doc, filename=path.name)

def parse_pdf_from_bytes(file_bytes: bytes, filename: str = "upload.pdf") -> ParsedDocument:
    """
    This function will
    1. Parse a PDF from raw bytes — this is what I'll call from FastAPI when receiving an UploadFile.
 
    Usage in a FastAPI route:
        contents = await file.read()
        doc = parse_pdf_from_bytes(contents, filename=file.filename)
 
    Args:
        file_bytes: raw PDF bytes
        filename:   original filename (for metadata only)
 
    2. Returns: ParsedDocument with one entry per page
    """
    try:
        #stream=True tells fitz to open from memory, not disk
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as e:
        raise PDFParseError(f"Could not open pdf from bytes: {e}") from e
    
    return _extract_pages(doc, filename=filename)

def _extract_pages(doc: fitz.Document, filename: str) -> ParsedDocument:
    """
    This is internal helper function that will iterate over pages, extract text, and clean it up.
 
    Text extraction strategy: "text" mode gives plain text in reading order.
    """
    pages: list[str] = []

    for page_num in range(len(doc)):
        page = doc[page_num]

        # get_text("text") returns a string for the whole page
        raw_text = page.get_text("text")

        # Clean up: collapse excessive whitespace but keep paragraph breaks
        cleaned = _clean_text(raw_text)

        # Skip pages that are essentially empty (cover images, blank pages)
        if cleaned:
            pages.append(cleaned)
        
    doc.close()

    if not pages:
        raise PDFParseError("No extractable text found. " "The PDF may be scanned (image-only). OCR not supported yet.")
    
    return ParsedDocument(
        filename=filename,
        pages=pages,
        metadata={
            "page_count": len(pages),
            "source": filename
        }
    )

def _clean_text(text: str) -> str:
    """
    Here I have to do a light cleaning pass. 
    I want to:
    - Remove lines that are pure whitespace
    - Collapse 3+ consecutive newlines to 2 (paragraph break)
    - Strip leading/trailing whitespace per line
 
    I deliberately do NOT strip all newlines — sentence boundaries matter for chunking quality.
    """
    lines = text.splitlines()

    # Strip each line
    stripped = [line.strip() for line in lines]

    # Join back and collapse blank lines (3+ → 2)
    joined = "\n".join(stripped)

    import re
    cleaned = re.sub(r"\n{3,}", "\n\n", joined)

    return cleaned.strip()
