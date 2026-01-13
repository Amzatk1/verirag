from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from src.utils.logging import get_logger

logger = get_logger(__name__)


class Rewriter:
    """
    Extractive rewriter:
    - DOES NOT call an LLM (so it's safe + deterministic)
    - Builds the final answer directly from supported/partial claims
    - Adds per-claim citations like: [chunk:doc_1]
    """

    def __init__(
        self,
        llm: Any = None,  # kept for compatibility; not used by extractive rewrite
        include_partial: bool = True,
        max_sources_per_claim: int = 3,
    ):
        self.llm = llm
        self.include_partial = include_partial
        self.max_sources_per_claim = max_sources_per_claim

    def rewrite(
        self,
        answer_text: str,
        claims: Sequence[Any],
        verifications: Sequence[Any],
        *,
        fallback_message: str = "Insufficient evidence in the retrieved documents.",
    ) -> str:
        """
        Returns a repaired answer as a bulleted list of supported claims with citations.

        Assumptions (based on your pipeline logs):
        - verifications contain objects with:
            .claim_id (e.g., "claim_0"),
            .label ("SUPPORTED"/"PARTIAL"/"UNSUPPORTED"),
            .evidence_chunk_ids (list[str])
        - claims is either:
            - list[str], OR
            - list[objects] with a .text field
        """

        claim_map = self._build_claim_map(claims)
        picked: List[Tuple[str, str]] = []  # (claim_text, citations_str)
        seen_claim_texts: Set[str] = set()

        allow_labels = {"SUPPORTED"}
        if self.include_partial:
            allow_labels.add("PARTIAL")

        for v in verifications:
            label = getattr(v, "label", None)
            if label not in allow_labels:
                continue

            claim_id = getattr(v, "claim_id", None)
            claim_text = claim_map.get(claim_id, "").strip()
            if not claim_text:
                continue

            # Deduplicate identical claim texts (prevents repetition spirals)
            key = self._normalize_key(claim_text)
            if key in seen_claim_texts:
                continue
            seen_claim_texts.add(key)

            chunk_ids = list(getattr(v, "evidence_chunk_ids", []) or [])
            
            # Citation Guardrail:
            # - If SUPPORTED: show 1 best source
            # - If PARTIAL: show top 2 sources (to show why it was partial)
            limit = 1 if label == "SUPPORTED" else 2
            citations = self._format_citations(chunk_ids, limit=min(limit, self.max_sources_per_claim))

            # If somehow a claim is "SUPPORTED" but has no evidence ids, still show the claim,
            # but without citations (better than crashing).
            picked.append((claim_text, citations))

        if not picked:
            logger.info("No supported claims found; returning fallback message.")
            return fallback_message

        lines = []
        for claim_text, citations in picked:
            if citations:
                lines.append(f"- {claim_text} {citations}")
            else:
                lines.append(f"- {claim_text}")

        logger.info("Answer rewritten using supported claims with citations.")
        return "\n".join(lines)

    # ------------------------
    # Helpers
    # ------------------------

    def _build_claim_map(self, claims: Sequence[Any]) -> Dict[str, str]:
        """
        Map claim_id -> claim_text using the same indexing scheme as the verifier ("claim_0", "claim_1", ...).
        """
        claim_map: Dict[str, str] = {}
        for i, c in enumerate(claims):
            claim_id = f"claim_{i}"
            if isinstance(c, str):
                claim_map[claim_id] = c
            else:
                # common pattern: Claim(text="...")
                claim_map[claim_id] = str(getattr(c, "text", "")).strip()
        return claim_map

    def _format_citations(self, chunk_ids: List[str], limit: int = 3) -> str:
        """
        Formats citations as: [chunk:id1] [chunk:id2] ...
        """
        if not chunk_ids:
            return ""

        # unique + stable order
        seen: Set[str] = set()
        unique: List[str] = []
        for cid in chunk_ids:
            cid = str(cid).strip()
            if not cid or cid in seen:
                continue
            seen.add(cid)
            unique.append(cid)

        unique = unique[: max(0, int(limit))] if limit else unique
        return " ".join([f"[chunk:{cid}]" for cid in unique])

    def _normalize_key(self, text: str) -> str:
        """
        Lightweight normalization for dedupe.
        """
        return " ".join(text.strip().split()).lower()