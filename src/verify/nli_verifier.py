from dataclasses import dataclass, field
from typing import List, Dict, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.claims.extractor import Claim
from src.retrieve.retriever import RetrievedChunk
from src.utils.logging import get_logger
from src.utils.timing import timer

logger = get_logger(__name__)

@dataclass
class ClaimVerification:
    claim_id: str
    label: str  # SUPPORTED, PARTIAL, UNSUPPORTED
    confidence: float
    evidence_chunk_ids: List[str] = field(default_factory=list)
    evidence_texts: List[str] = field(default_factory=list)

class NLIVerifier:
    """
    Verifies claims against evidence using an NLI Cross-Encoder model.
    """
    def __init__(self, model_name: str = "cross-encoder/nli-distilroberta-base"):
        logger.info(f"Loading NLI model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    @timer("nli_verify")
    def verify(
        self, 
        claims: List[Claim], 
        alignment: Dict[str, List[RetrievedChunk]],
        supported_threshold: float = 0.7,
        partial_threshold: float = 0.3
    ) -> List[ClaimVerification]:
        verifications = []

        for claim in claims:
            evidence_chunks = alignment.get(claim.claim_id, [])
            if not evidence_chunks:
                verifications.append(ClaimVerification(
                    claim_id=claim.claim_id,
                    label="UNSUPPORTED",
                    confidence=0.0
                ))
                continue

            # Batch scoring for efficiency
            pairs = [(chunk.chunk.text, claim.text) for chunk in evidence_chunks]
            
            with torch.no_grad():
                inputs = self.tokenizer(
                    pairs, 
                    padding=True, 
                    truncation=True, 
                    return_tensors="pt"
                ).to(self.device)
                outputs = self.model(**inputs)
                # cross-encoder/nli-distilroberta-base outputs: [contradiction, neutral, entailment]
                # we want entailment score (index 2)
                probs = torch.softmax(outputs.logits, dim=1)
                entailment_scores = probs[:, 2].tolist()
            
            # Pick best evidence
            max_score = max(entailment_scores)
            best_idx = entailment_scores.index(max_score)
            best_chunk = evidence_chunks[best_idx]

            label = "UNSUPPORTED"
            if max_score >= supported_threshold:
                label = "SUPPORTED"
            elif max_score >= partial_threshold:
                label = "PARTIAL"
            
            verifications.append(ClaimVerification(
                claim_id=claim.claim_id,
                label=label,
                confidence=max_score,
                evidence_chunk_ids=[best_chunk.chunk.chunk_id],
                evidence_texts=[best_chunk.chunk.text]
            ))
            
        logger.info(f"Verified {len(verifications)} claims.")
        return verifications
