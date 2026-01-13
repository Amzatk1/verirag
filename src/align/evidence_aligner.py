from typing import List, Dict
from src.claims.extractor import Claim
from src.retrieve.retriever import Retriever, RetrievedChunk
from src.utils.logging import get_logger
from src.utils.timing import timer

logger = get_logger(__name__)

class EvidenceAligner:
    """
    Aligns each claim with the most relevant evidence chunks.
    Uses the same retriever to find specific evidence for each atomic claim.
    """
    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    @timer("align_evidence")
    def align(self, claims: List[Claim], top_k: int = 3) -> Dict[str, List[RetrievedChunk]]:
        """
        For each claim, retrieves the top-k most relevant evidence chunks.
        """
        alignment = {}
        for claim in claims:
            logger.info(f"Aligning evidence for claim: {claim.claim_id}")
            chunks = self.retriever.retrieve(claim.text, top_k=top_k)
            alignment[claim.claim_id] = chunks
            
        logger.info(f"Aligned evidence for {len(claims)} claims.")
        return alignment
