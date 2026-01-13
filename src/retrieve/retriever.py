from dataclasses import dataclass
from typing import List
import numpy as np
from src.chunking.chunker import Chunk
from src.embeddings.encoder import Encoder
from src.index.faiss_index import FAISSIndex
from src.utils.logging import get_logger
from src.utils.timing import timer

logger = get_logger(__name__)

@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float

class Retriever:
    """
    Orchestrates query embedding and index search.
    """
    def __init__(self, encoder: Encoder, index: FAISSIndex):
        self.encoder = encoder
        self.index = index

    @timer("retrieve_chunks")
    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        """
        Retrieves top-k relevant chunks for a query.
        """
        query_embedding = self.encoder.encode([query])
        results = self.index.search(query_embedding, top_k)
        
        retrieved_chunks = []
        for meta, score in results:
            chunk = Chunk(
                chunk_id=meta["chunk_id"],
                doc_id=meta["doc_id"],
                source=meta["source"],
                text=meta["text"],
                start_char=meta["start_char"],
                end_char=meta["end_char"]
            )
            retrieved_chunks.append(RetrievedChunk(chunk=chunk, score=score))
            
        logger.info(f"Retrieved {len(retrieved_chunks)} chunks for query: {query}")
        return retrieved_chunks
