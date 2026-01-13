from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from src.utils.logging import get_logger
from src.utils.timing import timer

logger = get_logger(__name__)

class Encoder:
    """
    Wraps sentence-transformers for text encoding.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

    @timer("encode_text")
    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encodes a list of strings into embeddings.
        """
        logger.info(f"Encoding {len(texts)} texts...")
        embeddings = self.model.encode(
            texts, 
            batch_size=batch_size, 
            show_progress_bar=True, 
            convert_to_numpy=True
        )
        return embeddings
