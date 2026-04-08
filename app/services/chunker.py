"""
Takes a ParsedDocument and splits it into small, overlapping chunks suitable for embedding and retrieval.

WHY chunking matters:
- LLMs have context limits — we can't embed the whole document
- Smaller chunks = more precise retrieval (we retrieve only what's relevant)
- Overlap ensures a sentence split at a boundary isn't lost in either chunk

The STRATEGY used here is RecursiveCharacterTextSplitter from LangChain.
It tries to split on paragraph breaks (\n\n) first, then sentences (\n),
then words ( ), then characters — in that priority order. This preserves
semantic coherence much better than naive fixed-size splitting.

Also metadata is attached to every chunk: source filename + page number.
This metadata gets stored alongside the embedding in the vector DB and
comes back on retrieval — so answers can cite example "page 4 of paper.pdf".
"""

from dataclasses import dataclass, field
from langchain_text_splitters import RecursiveCharacterTextSplitter


from app.services.pdf_parser import ParsedDocument

@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""

    def __post_init__(self):
        # Guarantee chunk_id is always populated
        if not self.chunk_id:
            src = self.metadata.get("source", "unknown")
            page = self.metadata.get("page", 0)
            idx = self.metadata.get("chunk_index", 0)
            self.chunk_id = f"{src}::p{page}::c{idx}"


def chunk_document(doc: ParsedDocument, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Chunk]:
    """
    This split a ParsedDocument into overlapping Chunks.
 
    It takes Args:
        doc:            the parsed PDF output from pdf_parser.py
        chunk_size:     target size of each chunk in characters
        chunk_overlap:  how many characters of overlap between adjacent chunks prevents context loss at split boundaries
 
    It Returns:
        List of Chunk objects, each with text + metadata
 
    The design decision: page-by-page vs full-document chunking:
    I chunk page-by-page rather than the entire document at once.
    This means every chunk carries an accurate page_number in its metadata.
    The slight downside is that a sentence spanning a page break gets split — Will handle this later
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # These are the separators tried in order (highest priority first):
        # paragraph → newline → space → character
        separators = ["\n\n", "\n", " ", ""],
        length_function = len
    )
    all_chunks: list[Chunk] = []
    chunk_counter = 0               # global index across the whole document

    for page_index, page_text in enumerate(doc.pages):
        page_number = page_index + 1

        # Skip pages with too little content to be useful
        if len(page_text.strip()) < 50:
            continue
        
        # Split this page's text into raw string chunks
        raw_chunks: list[str] = splitter.split_text(page_text)

        for local_index, text in enumerate(raw_chunks):
            # Skip degenerate chunks (whitespace-only, too short to be useful)
            if len(text.strip()) < 20:
                continue

            chunk = Chunk(
                text=text.strip(),
                metadata={
                    "source":doc.filename,
                    "page": page_number,
                    "chunk_index": chunk_counter,
                    "local_index": local_index,         # position within this page
                    "total_pages": doc.page_count
                },
            )
            all_chunks.append(chunk)
            chunk_counter += 1
    
    return all_chunks

def chunk_stats(chunks: list[Chunk]) -> dict:
    """
    This is a Diagnostic helper function that will be called during development to understand
    what the chunker is producing before committing to embedding costs.
 
    Example usage:
        chunks = chunk_document(doc)
        print(chunk_stats(chunks))
    """
    if not chunks:
        return {"count":0}
    
    lengths = [len(c.text) for c in chunks]
    pages = {c.metadata.get("page") for c in chunks}

    return {
        "count": len(chunks),
        "page_covered": sorted(pages),
        "avg_length": round(sum(lengths) / len(lengths)),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "total_chars": sum(lengths),
    }


