import faiss
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from src.chunking.chunker import Chunk
from src.utils.logging import get_logger
from src.utils.io import save_json, load_json
from src.utils.timing import timer

logger = get_logger(__name__)

class FAISSIndex:
    """
    Manages a FAISS vector index and its associated metadata.
    """
    def __init__(self, index_type: str = "FlatL2"):
        self.index_type = index_type
        self.index = None
        self.chunk_metadata: List[Dict[str, Any]] = []

    @timer("build_index")
    def build(self, embeddings: np.ndarray, chunks: List[Chunk]):
        """
        Builds the FAISS index from embeddings and chunks.
        """
        dim = embeddings.shape[1]
        
        if self.index_type == "FlatL2":
            self.index = faiss.IndexFlatL2(dim)
        else:
            # Simple fallback to FlatL2 if type not recognized for this demo
            logger.warning(f"Unsupported index type {self.index_type}, falling back to FlatL2")
            self.index = faiss.IndexFlatL2(dim)
        
        self.index.add(embeddings.astype('float32'))
        
        # Store metadata to map index IDs back to Chunks
        self.chunk_metadata = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "source": c.source,
                "text": c.text,
                "start_char": c.start_char,
                "end_char": c.end_char
            } for c in chunks
        ]
        logger.info(f"Built FAISS index with {len(chunks)} items.")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Searches the index for the query embedding.
        """
        if self.index is None:
            raise ValueError("Index not built or loaded.")
        
        distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.chunk_metadata):
                results.append((self.chunk_metadata[idx], float(dist)))
        
        return results

    def save(self, path: str):
        """
        Saves index and metadata.
        """
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        
        faiss.write_index(self.index, str(p / "index.faiss"))
        save_json(self.chunk_metadata, str(p / "metadata.json"))
        logger.info(f"Saved FAISS index to {path}")

    def load(self, path: str):
        """
        Loads index and metadata.
        """
        p = Path(path)
        self.index = faiss.read_index(str(p / "index.faiss"))
        self.chunk_metadata = load_json(str(p / "metadata.json"))
        logger.info(f"Loaded FAISS index from {path}")
