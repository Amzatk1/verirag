from __future__ import annotations

import re
import numpy as np
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# Robust type alias for verification objects (can be dict or object)
VerificationItem = Union[Dict[str, Any], Any]

def extract_citations(text: Optional[str]) -> List[str]:
    """
    Parses `[chunk:XYZ]` and returns unique citations in appearance order.
    """
    if not text:
        return []
    # Regex to capture content inside [chunk:...]
    # We assume IDs don't contain ']'
    matches = re.findall(r"\[chunk:([^\]]+)\]", text)
    
    unique: List[str] = []
    seen: Set[str] = set()
    for m in matches:
        m = m.strip()
        if m and m not in seen:
            unique.append(m)
            seen.add(m)
    return unique

def citation_precision_recall(pred: List[str], gold: List[str]) -> Tuple[Optional[float], Optional[float]]:
    """
    Computes precision/recall for citations.
    Returns (None, None) if gold list is empty (cannot compute).
    """
    if not gold:
        return None, None
    
    pred_set = set(pred)
    gold_set = set(gold)
    
    # Precision: fraction of predicted that are correct
    if not pred_set:
        precision = 0.0  # Predicted nothing, but allowed? Usually 0 if gold existed.
        if not gold_set:
            precision = 1.0 # Both empty
    else:
        precision = len(pred_set & gold_set) / len(pred_set)
        
    # Recall: fraction of gold that were found
    if not gold_set:
        recall = 1.0 # Should have been caught by early check, but for safety
    else:
        recall = len(pred_set & gold_set) / len(gold_set)
        
    return precision, recall

def is_abstained(text: Optional[str]) -> bool:
    """
    Returns true if text contains 'Insufficient evidence' (case-insensitive) OR is empty/None.
    """
    if not text or not text.strip():
        return True
    
    normalized = text.strip().lower()
    triggers = [
        "insufficient evidence",
        "no sufficient evidence",
        "cannot answer",
        "i cannot answer",
        "cannot be answered"
    ]
    return any(t in normalized for t in triggers)

def compute_groundedness_ratio(text: Optional[str]) -> float:
    """
    Computes percentage of non-empty lines that contain at least one citation.
    """
    if not text:
        return 0.0
    
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if not lines:
        return 0.0
        
    cited_lines = 0
    for line in lines:
        if re.search(r"\[chunk:[^\]]+\]", line):
            cited_lines += 1
            
    return cited_lines / len(lines)

def per_example_verification_counts(verifications: List[VerificationItem]) -> Dict[str, int]:
    """
    Returns dict with supported/partial/unsupported counts.
    Handles both objects and dicts.
    """
    counts = {"supported": 0, "partial": 0, "unsupported": 0}
    if not verifications:
        return counts
        
    for v in verifications:
        label = ""
        if isinstance(v, dict):
            label = v.get("label", "")
        else:
            label = getattr(v, "label", "")
            
        label = label.lower()
        if "supported" in label and "un" not in label:
            counts["supported"] += 1
        elif "partial" in label:
            counts["partial"] += 1
        elif "unsupported" in label:
            counts["unsupported"] += 1
            
    return counts

def compute_ucr(verifications: List[VerificationItem]) -> float:
    """
    Computes Unsupported Claim Rate (UCR).
    """
    if not verifications:
        return 0.0
    
    counts = per_example_verification_counts(verifications)
    total = len(verifications)
    return counts["unsupported"] / total

def compute_src(verifications: List[VerificationItem]) -> float:
    """
    Computes Supported Claim Rate (SRC).
    """
    if not verifications:
        return 0.0
        
    counts = per_example_verification_counts(verifications)
    total = len(verifications)
    return counts["supported"] / total

def compute_avg_confidence(verifications: List[VerificationItem]) -> float:
    """
    Computes average entailment confidence.
    """
    if not verifications:
        return 0.0
    
    scores = []
    for v in verifications:
        if isinstance(v, dict):
            s = v.get("confidence", 0.0) or v.get("score", 0.0)
        else:
            s = getattr(v, "confidence", 0.0)
        scores.append(float(s))
        
    return float(np.mean(scores))

def compute_pipeline_metrics(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Helper to compute metrics for a single run result dict.
    """
    verifications = results.get("verifications", [])
    repaired = results.get("repaired_answer")
    
    return {
        "src": compute_src(verifications),
        "ucr": compute_ucr(verifications),
        "avg_confidence": compute_avg_confidence(verifications),
        "abstained": is_abstained(repaired),
        "total_latency": results.get("total_latency", 0.0)
    }
