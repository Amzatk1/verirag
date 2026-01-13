from src.chunking.chunker import Chunker
from src.ingest.loader import Document

def test_chunker_deterministic():
    chunker = Chunker(chunk_size=100, chunk_overlap=10)
    doc = Document(doc_id="test", source="test.txt", text="This is a long test string that should be split into multiple chunks for verification.")
    
    chunks1 = chunker.chunk_documents([doc])
    chunks2 = chunker.chunk_documents([doc])
    
    assert len(chunks1) == len(chunks2)
    assert chunks1[0].text == chunks2[0].text
    assert chunks1[0].chunk_id == "test_0"

def test_chunker_overlap():
    chunker = Chunker(chunk_size=20, chunk_overlap=5)
    doc = Document(doc_id="test", source="test.txt", text="123456789012345678901234567890")
    chunks = chunker.chunk_documents([doc])
    
    # Chunk 0: 0-20
    # Chunk 1: (20-5)=15 to (15+20)=35 -> 15-30
    assert len(chunks) == 2
    assert chunks[1].start_char == 15
