import unittest
from unittest.mock import MagicMock, patch
import torch
from src.verify.nli_verifier import NLIVerifier, ClaimVerification
from src.claims.extractor import Claim
from src.retrieve.retriever import RetrievedChunk, Chunk

class TestNLIVerifier(unittest.TestCase):
    def setUp(self):
        # Mock the tokenizer and model
        with patch('transformers.AutoTokenizer.from_pretrained') as mock_tokenizer, \
             patch('transformers.AutoModelForSequenceClassification.from_pretrained') as mock_model:
            self.verifier = NLIVerifier("dummy-model")
            self.verifier.tokenizer = MagicMock()
            self.verifier.model = MagicMock()
            self.verifier.device = "cpu"

    def test_verify_unsupported_no_evidence(self):
        claim = Claim(claim_id="c1", text="Sky is green", sentence_index=0)
        alignment = {} # No evidence
        
        results = self.verifier.verify([claim], alignment)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].label, "UNSUPPORTED")
        self.assertEqual(results[0].confidence, 0.0)

    def test_verify_mocked_inference(self):
        # Create dummy inputs
        claim = Claim(claim_id="c1", text="Sky is blue", sentence_index=0)
        chunk = Chunk(chunk_id="ch1", doc_id="d1", source="s1", text="The sky appears blue.", start_char=0, end_char=20)
        retrieved_chunk = RetrievedChunk(chunk=chunk, score=0.9)
        alignment = {"c1": [retrieved_chunk]}
        
        # Mock tokenizer output
        self.verifier.tokenizer.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
        
        # Mock model output: logits -> [contradiction, neutral, entailment]
        # We want high entailment (index 2)
        mock_output = MagicMock()
        mock_output.logits = torch.tensor([[-2.0, -1.0, 5.0]]) # Softmax will give ~1.0 to index 2
        self.verifier.model.return_value = mock_output
        
        results = self.verifier.verify([claim], alignment)
        
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].label, "SUPPORTED")
        self.assertGreater(results[0].confidence, 0.9)

if __name__ == '__main__':
    unittest.main()
