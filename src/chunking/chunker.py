from dataclasses import dataclass
from typing import List
from src.ingest.loader import Document
from src.utils.logging import get_logger

logger = get_logger(__name__)

@dataclass
class Chunk:
    chunk_id: str  # doc_id + index
    doc_id: str
    source: str
    text: str
    start_char: int
    end_char: int

class Chunker:
    """
    Splits documents into overlapping chunks.
    """
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        all_chunks = []
        for doc in documents:
            doc_chunks = self._chunk_text(doc)
            all_chunks.extend(doc_chunks)
        logger.info(f"Created {len(all_chunks)} chunks from {len(documents)} documents.")
        return all_chunks

    def _chunk_text(self, doc: Document) -> List[Chunk]:
        text = doc.text
        chunks = []
        
        if not text:
            return chunks

        start = 0
        idx = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]
            
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}_{idx}",
                doc_id=doc.doc_id,
                source=doc.source,
                text=chunk_text,
                start_char=start,
                end_char=end
            ))
            
            idx += 1
            if end == len(text):
                break
            start += self.chunk_size - self.chunk_overlap
            
        return chunks
