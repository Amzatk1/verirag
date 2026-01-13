from typing import List
from src.ingest.loader import Document
from src.utils.text import clean_text
from src.utils.logging import get_logger

logger = get_logger(__name__)

class TextNormalizer:
    """
    Normalizes text in Documents.
    """
    def normalize_documents(self, documents: List[Document]) -> List[Document]:
        normalized_docs = []
        for doc in documents:
            clean_t = clean_text(doc.text)
            normalized_docs.append(Document(
                doc_id=doc.doc_id,
                source=doc.source,
                text=clean_t
            ))
        logger.info(f"Normalized {len(normalized_docs)} documents.")
        return normalized_docs
