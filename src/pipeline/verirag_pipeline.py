import time
import json
import os
from typing import Dict, Any, List, Optional

from src.ingest.loader import DocumentLoader
from src.ingest.normalize import TextNormalizer
from src.chunking.chunker import Chunker
from src.embeddings.encoder import Encoder
from src.index.faiss_index import FAISSIndex
from src.retrieve.retriever import Retriever
from src.generate.openai_llm import OpenAILLM
from src.generate.local_llm import LocalLLM
from src.generate.prompt_templates import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.claims.extractor import ClaimExtractor
from src.align.evidence_aligner import EvidenceAligner
from src.verify.nli_verifier import NLIVerifier
from src.repair.rewriter import Rewriter
from src.utils.logging import setup_logging, get_logger
from src.utils.timing import get_timings, clear_timings, timer

logger = get_logger(__name__)


class VeriRAGPipeline:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        setup_logging()

        self.loader = DocumentLoader(config["raw_data_dir"])
        self.normalizer = TextNormalizer()
        self.chunker = Chunker(
            chunk_size=config["chunking"]["chunk_size"],
            chunk_overlap=config["chunking"]["chunk_overlap"],
        )
        self.encoder = Encoder(config["retrieval"]["embedding_model"])
        self.index = FAISSIndex(config["retrieval"]["faiss_index_type"])
        self.retriever = Retriever(self.encoder, self.index)

        if config["generation"]["model_type"] == "openai":
            self.llm = OpenAILLM(config["generation"]["model_name"])
            self._ctx_limit_tokens = 6000  # generous; OpenAI backend can handle more
        else:
            self.llm = LocalLLM(config["generation"]["local_model_name"])
            # gpt-neo-125M ~2048 context; keep evidence small to leave room for prompts
            self._ctx_limit_tokens = 1200

        self.claim_extractor = ClaimExtractor(
            max_claims=config["verification"].get("max_claims", 15),
            max_chars_per_claim=config["verification"].get("max_chars_per_claim", 220),
            min_chars_per_claim=config["verification"].get("min_chars_per_claim", 12)
        )
        self.aligner = EvidenceAligner(self.retriever)
        self.verifier = NLIVerifier(config["verification"]["nli_model"])
        self.rewriter = Rewriter(self.llm)

    @timer("build_corpus")
    def build_corpus(self) -> None:
        docs = self.loader.load_all()
        normalized_docs = self.normalizer.normalize_documents(docs)
        chunks = self.chunker.chunk_documents(normalized_docs)

        embeddings = self.encoder.encode([c.text for c in chunks])
        self.index.build(embeddings, chunks)
        self.index.save(self.config["processed_data_dir"])
        logger.info("Corpus built and indexed.")

    def _safe_generation_kwargs(self) -> Dict[str, Any]:
        gen = dict(self.config.get("generation", {}))
        for k in ["model_type", "model_name", "local_model_name"]:
            gen.pop(k, None)
        return gen

    def _format_evidence(self, retrieved_chunks) -> str:
        return "\n\n".join([f"[chunk:{rc.chunk.chunk_id}] {rc.chunk.text}" for rc in retrieved_chunks])

    def _truncate_text_by_tokens(self, text: str, token_limit: int) -> str:
        """
        Uses the embedder tokenizer (approx) to truncate evidence text.
        Keeps the START of the evidence (most relevant chunks should already be first).
        """
        if not text.strip():
            return text

        # Use encoder's model tokenizer if available; fallback to naive char cut.
        tok = getattr(self.encoder, "tokenizer", None)
        if tok is None:
            # crude fallback
            return text[: min(len(text), token_limit * 4)]

        ids = tok(text, truncation=False, return_tensors="pt")["input_ids"][0]
        if ids.shape[0] <= token_limit:
            return text

        truncated_ids = ids[:token_limit]
        return tok.decode(truncated_ids, skip_special_tokens=True)

    def _normalize_alignment_for_verifier(self, claims: List[Any], alignment: Any) -> Dict[str, Any]:
        by_id: Dict[str, Any] = {}

        if isinstance(alignment, (list, tuple)) and len(alignment) == len(claims):
            for i, ev in enumerate(alignment):
                by_id[f"claim_{i}"] = ev
            return by_id

        if isinstance(alignment, dict):
            if all(isinstance(k, str) and k.startswith("claim_") for k in alignment.keys()):
                return alignment
            for i, claim_text in enumerate(claims):
                by_id[f"claim_{i}"] = alignment.get(claim_text, [])
            return by_id

        for i in range(len(claims)):
            by_id[f"claim_{i}"] = []
        return by_id

    def _log_verification_summary(self, verifications: Any) -> None:
        counts = {"SUPPORTED": 0, "PARTIAL": 0, "UNSUPPORTED": 0}

        def bump(label: str) -> None:
            lu = str(label).upper()
            if lu in counts:
                counts[lu] += 1

        if isinstance(verifications, list):
            for v in verifications:
                if hasattr(v, "label"):
                    bump(getattr(v, "label"))
                elif isinstance(v, dict) and "label" in v:
                    bump(v["label"])
                elif isinstance(v, str):
                    bump(v)

        total = sum(counts.values())
        if total:
            msg = (
                f"Verification summary: SUPPORTED={counts['SUPPORTED']} "
                f"PARTIAL={counts['PARTIAL']} UNSUPPORTED={counts['UNSUPPORTED']} (total={total})"
            )
            logger.info(msg)
            print(msg)

    def _supported_claims_from_verifications(self, claims: List[Any], verifications: Any) -> List[str]:
        """
        Extract supported claims based on verifier output.
        Supported claims are returned as strings.
        """
        supported: List[str] = []

        if isinstance(verifications, list) and len(verifications) > 0:
            # If ClaimVerification objects (preferred)
            if hasattr(verifications[0], "claim_id") and hasattr(verifications[0], "label"):
                for v in verifications:
                    if str(getattr(v, "label", "")).upper() == "SUPPORTED":
                        cid = getattr(v, "claim_id", "")
                        # Try to find the original claim text by index mapping
                        if isinstance(cid, str) and cid.startswith("claim_"):
                            try:
                                idx = int(cid.split("_")[1])
                                if 0 <= idx < len(claims):
                                    # claims is a list of Claim objects
                                    c_obj = claims[idx]
                                    if hasattr(c_obj, "text"):
                                        supported.append(c_obj.text)
                                    else:
                                        supported.append(str(c_obj))
                            except Exception:
                                pass
                return supported

            # Dict-based (older format)
            if isinstance(verifications[0], dict):
                for item in verifications:
                    if str(item.get("label", "")).upper() == "SUPPORTED":
                        c = item.get("claim")
                        if isinstance(c, str):
                            supported.append(c)
                return supported

        return supported

    @timer("answer_query")
    def answer_query(self, query: str) -> Dict[str, Any]:
        clear_timings()
        start_time = time.time()

        # 1) Retrieve
        retrieved_chunks = self.retriever.retrieve(query, top_k=self.config["retrieval"]["top_k"])
        evidence_text_full = self._format_evidence(retrieved_chunks)

        # ✅ truncate evidence to avoid local model crashing
        evidence_text = self._truncate_text_by_tokens(evidence_text_full, self._ctx_limit_tokens)

        # 2) Generate (draft)
        prompt = SYSTEM_PROMPT + "\n" + USER_PROMPT_TEMPLATE.format(
            evidence_text=evidence_text,
            query=query,
        )
        answer_text = self.llm.generate(prompt, **self._safe_generation_kwargs())

        # 3) Extract claims
        claims = self.claim_extractor.extract(answer_text)

        # 4) Align + Verify
        raw_alignment = self.aligner.align(claims, top_k=self.config["verification"]["alignment_top_k"])
        alignment = self._normalize_alignment_for_verifier(claims, raw_alignment)

        verifications = self.verifier.verify(
            claims,
            alignment,
            supported_threshold=self.config["verification"]["entailment_threshold"],
            partial_threshold=self.config["verification"]["partial_threshold"],
        )
        self._log_verification_summary(verifications)

        # 5) Repair
        repaired_answer: Optional[str] = None
        if self.config["pipeline"].get("use_repair", False):
            repaired_answer = self.rewriter.rewrite(
                answer_text=answer_text,
                claims=claims,
                verifications=verifications
            )
        
        supported_claims = self._supported_claims_from_verifications(claims, verifications)

        total_latency = time.time() - start_time

        result = {
            "query": query,
            "retrieved_chunks": [c.chunk.chunk_id for c in retrieved_chunks],
            "evidence_text": evidence_text,
            "answer_text": answer_text,
            "claims": [c.text for c in claims] if (claims and hasattr(claims[0], "text")) else (claims or []),
            "verifications": [
                {
                    "claim_id": v.claim_id,
                    "label": v.label,
                    "confidence": v.confidence,
                    "evidence_chunk_ids": v.evidence_chunk_ids
                } for v in verifications
            ],
            "supported_claims": supported_claims,
            "repaired_answer": repaired_answer,
            "timings": get_timings(),
            "total_latency": total_latency,
        }

        # Persist last run for auditing
        try:
            os.makedirs(self.config["processed_data_dir"], exist_ok=True)
            last_run_path = os.path.join(self.config["processed_data_dir"], "last_run.json")
            with open(last_run_path, "w") as f:
                json.dump(result, f, indent=2)
            logger.info(f"Run summary saved to {last_run_path}")
        except Exception as e:
            logger.warning(f"Failed to save run summary: {e}")

        return result