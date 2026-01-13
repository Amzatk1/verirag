from typing import List, Dict, Any
from src.pipeline.verirag_pipeline import VeriRAGPipeline
from src.utils.timing import timer

class Baselines:
    """
    Implements baseline methods for comparison.
    """
    def __init__(self, pipeline: VeriRAGPipeline):
        self.pipeline = pipeline

    @timer("baseline_llm_only")
    def run_llm_only(self, query: str) -> Dict[str, Any]:
        """
        Baseline A: LLM-only (no retrieval).
        """
        # Simply ask the LLM without any context
        prompt = f"Question: {query}\n\nAnswer:"
        answer = self.pipeline.llm.generate(prompt)
        return {
            "query": query,
            "answer_text": answer,
            "method": "LLM-only"
        }

    @timer("baseline_vanilla_rag")
    def run_vanilla_rag(self, query: str) -> Dict[str, Any]:
        """
        Baseline B: Vanilla RAG (retrieval + answer, no verification).
        """
        # Run retrieval and generation parts of the pipeline only
        retrieved_chunks = self.pipeline.retriever.retrieve(query, top_k=self.pipeline.config["retrieval"]["top_k"])
        evidence_text = "\n\n".join([f"[chunk:{c.chunk.chunk_id}] {c.chunk.text}" for c in retrieved_chunks])
        
        from src.generate.prompt_templates import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
        prompt = SYSTEM_PROMPT + "\n" + USER_PROMPT_TEMPLATE.format(
            evidence_text=evidence_text, 
            query=query
        )
        answer = self.pipeline.llm.generate(prompt)
        
        return {
            "query": query,
            "answer_text": answer,
            "method": "Vanilla RAG",
            "retrieved_chunks": [c.chunk.chunk_id for c in retrieved_chunks]
        }
