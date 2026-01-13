import pytest
import numpy as np
from unittest.mock import MagicMock
from src.retrieve.retriever import Retriever, RetrievedChunk
from src.chunking.chunker import Chunk

def test_retriever_counts():
    mock_encoder = MagicMock()
    mock_encoder.encode.return_value = np.zeros((1, 384))
    
    mock_index = MagicMock()
    # Return 3 mock results
    mock_index.search.return_value = [
        ({"chunk_id": "c1", "doc_id": "d1", "source": "s1", "text": "t1", "start_char": 0, "end_char": 2}, 0.1),
        ({"chunk_id": "c2", "doc_id": "d1", "source": "s1", "text": "t2", "start_char": 2, "end_char": 4}, 0.2),
        ({"chunk_id": "c3", "doc_id": "d1", "source": "s1", "text": "t3", "start_char": 4, "end_char": 6}, 0.3)
    ]
    
    retriever = Retriever(mock_encoder, mock_index)
    results = retriever.retrieve("query", top_k=3)
    
    assert len(results) == 3
    assert isinstance(results[0], RetrievedChunk)
    assert results[0].chunk.chunk_id == "c1"
