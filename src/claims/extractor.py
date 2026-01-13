import re
from dataclasses import dataclass
from typing import List, Optional

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Claim:
    claim_id: str
    text: str


class ClaimExtractor:
    """
    Extracts claims from model output.

    Goals:
    - Keep claims short (better retrieval + NLI)
    - Dedupe aggressively (reduces repeated alignment/NLI work)
    - Cap the number of claims (stability + speed)
    """

    def __init__(
        self,
        max_claims: int = 15,
        max_chars_per_claim: int = 220,
        min_chars_per_claim: int = 12,
        drop_patterns: Optional[List[str]] = None,
    ):
        self.max_claims = max_claims
        self.max_chars_per_claim = max_chars_per_claim
        self.min_chars_per_claim = min_chars_per_claim

        # Drop junk / boilerplate lines that cause “claim spam”
        self.drop_regexes = [re.compile(p, re.IGNORECASE) for p in (drop_patterns or [
            r"^the following is a revised version",
            r"^according to the (retrieved )?document",
            r"^insufficient evidence",
            r"^error during",
            r"^timings",
            r"^verification summary",
            r"^\[chunk:",
        ])]

    def extract(self, text: str) -> List[Claim]:
        # 1) Split into candidate sentences/lines
        candidates = self._split_into_candidates(text)

        # 2) Clean + filter
        cleaned: List[str] = []
        for c in candidates:
            c2 = self._clean_candidate(c)
            if not c2:
                continue
            if len(c2) < self.min_chars_per_claim:
                continue
            
            # Filter out obvious fragments (e.g. ending in "-")
            if c2.endswith("-") or c2.endswith("…"):
                continue
                
            if any(r.search(c2) for r in self.drop_regexes):
                continue
            cleaned.append(c2)

        # 3) Dedupe
        cleaned = self._dedupe(cleaned)

        # 4) Cap
        cleaned = cleaned[: self.max_claims]

        claims = [Claim(claim_id=f"claim_{i}", text=t) for i, t in enumerate(cleaned)]
        logger.info(f"Extracted {len(claims)} claims (max={self.max_claims}).")
        return claims

    def _split_into_candidates(self, text: str) -> List[str]:
        text = text.strip()

        # Prefer bullets if present (often best “claim sized”)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        bulletish = [ln for ln in lines if ln.lstrip().startswith(("-", "•", "*"))]
        if bulletish:
            return bulletish

        # Otherwise sentence split (simple + robust)
        # Splits on . ! ? followed by whitespace/newline
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p.strip() for p in parts if p.strip()]

    def _clean_candidate(self, s: str) -> str:
        s = s.strip()

        # Strip bullet markers / numbering
        s = re.sub(r"^\s*[-•*]\s+", "", s)
        s = re.sub(r"^\s*\d+[\.\)]\s+", "", s)

        # Normalize whitespace
        s = re.sub(r"\s+", " ", s).strip()

        # Hard truncate (keeps NLI inputs smaller)
        if len(s) > self.max_chars_per_claim:
            # Try to truncate at word boundary
            truncated = s[: self.max_chars_per_claim]
            if " " in truncated:
                s = truncated.rsplit(" ", 1)[0] + "…"
            else:
                s = truncated + "…"

        return s

    def _dedupe(self, items: List[str]) -> List[str]:
        seen = set()
        out = []
        for it in items:
            key = re.sub(r"\s+", " ", it).strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(it)
        return out
