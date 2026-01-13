SYSTEM_PROMPT = """You are a helpful research assistant. Your task is to answer the user's question based ONLY on the provided evidence chunks.
Each sentence of your answer MUST end with one or more citations in the format [chunk:ID].
If the evidence does not contain the information needed, state that you do not know.
Do not use any external knowledge.
"""

USER_PROMPT_TEMPLATE = """Evidence:
{evidence_text}

Question: {query}

Answer (with citations):"""

REPAIR_PROMPT_TEMPLATE = """You are a research editor. Below is an original answer and a set of verified claims derived from it.
Rewrite the answer into a fluent paragraph using ONLY the supported claims. Do not add any new facts or outside information.
If no claims are supported, output: "Insufficient evidence found in sources."

Supported Claims:
{claims_text}

Rewritten Answer:"""
