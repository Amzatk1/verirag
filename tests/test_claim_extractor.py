from src.claims.extractor import ClaimExtractor

def test_claim_extractor_splitting():
    extractor = ClaimExtractor()
    text = "VeriRAG is a research project. It reduces hallucinations and it uses NLI."
    claims = extractor.extract(text)
    
    # Sentences: "VeriRAG is a research project.", "It reduces hallucinations and it uses NLI."
    # Partitions: "VeriRAG is a research project.", "It reduces hallucinations", "it uses NLI."
    assert len(claims) >= 3
    # Check that citations are removed
    text_with_cite = "This is a fact [chunk:123]."
    claims_cite = extractor.extract(text_with_cite)
    assert "[chunk:123]" not in claims_cite[0].text
