import streamlit as st
import yaml
from pathlib import Path
import sys
import os

# Ensure project root is in path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.pipeline.verirag_pipeline import VeriRAGPipeline
from src.utils.io import load_yaml

st.set_page_config(page_title="VeriRAG Demo", layout="wide")

st.title("🛡️ VeriRAG: Verifiable Retrieval-Augmented Generation")
st.markdown("Reducing hallucinations via claim-level evidence verification.")

@st.cache_resource
def get_pipeline():
    config = load_yaml("configs/default.yaml")
    # Check if index exists, if not build it or show warning
    pipeline = VeriRAGPipeline(config)
    if not (Path(config["processed_data_dir"]) / "index.faiss").exists():
        st.warning("Index not found. Please build the corpus first.")
    else:
        pipeline.index.load(config["processed_data_dir"])
    return pipeline

pipeline = get_pipeline()

query = st.text_input("Ask a question:", "What are the core components of VeriRAG?")

if st.button("Run Pipeline"):
    with st.spinner("Processing..."):
        results = pipeline.answer_query(query)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Original Generated Answer")
            st.write(results["answer_text"])
            
            st.subheader("Repaired Answer")
            if results["repaired_answer"]:
                st.success(results["repaired_answer"])
            else:
                st.info("No repair performed or insufficient evidence.")
        
        with col2:
            st.subheader("Claim Verification")
            for v in results["verifications"]:
                color = "green" if v.label == "SUPPORTED" else "orange" if v.label == "PARTIAL" else "red"
                st.markdown(f"""
                <div style="border: 1px solid {color}; padding: 10px; border-radius: 5px; margin-bottom: 10px;">
                    <strong>{v.claim_id}:</strong> {next(c.text for c in results["claims"] if c.claim_id == v.claim_id)}<br/>
                    <span style="color: {color}; font-weight: bold;">{v.label}</span> (Conf: {v.confidence:.2f})
                </div>
                """, unsafe_allow_html=True)

        st.divider()
        st.subheader("Retrieved Evidence Chunks")
        for chunk_id in results["retrieved_chunks"]:
            # Find the actual text from index metadata (this is a bit slow for demo but works)
            meta = next(m for m in pipeline.index.chunk_metadata if m["chunk_id"] == chunk_id)
            with st.expander(f"Chunk: {chunk_id} (Source: {meta['source']})"):
                st.write(meta["text"])
        
        st.divider()
        st.subheader("Performance Timings")
        st.json(results["timings"])
        st.write(f"**Total Latency:** {results['total_latency']:.2f}s")
